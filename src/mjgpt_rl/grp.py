from __future__ import annotations

from itertools import permutations
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence

RANK_REWARDS = (1., 1 / 3, -1 / 3, -1.)
TENHOU_7D_REWARDS = (2 / 3, 1 / 3, 0., -1.)
PERMUTATIONS = list(permutations(range(4)))  # zero-based rank by absolute player id


def round_feature(event: dict) -> list[float]:
    wind = {'E': 0, 'S': 1, 'W': 2, 'N': 3}[event['bakaze']]
    return [float(wind * 4 + event['kyoku'] - 1), float(event['honba']),
            float(event['kyotaku']), *[float(s) / 10000 for s in event['scores']]]


class GlobalRewardPredictor(nn.Module):
    """Independent implementation of the GRU/rank-permutation approach."""
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()
        self.config = dict(hidden_size=hidden_size, num_layers=num_layers)
        self.rnn = nn.GRU(7, hidden_size, num_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size * num_layers, hidden_size * num_layers),
                                  nn.ReLU(), nn.Linear(hidden_size * num_layers, 24))
        self.register_buffer('permutations', torch.tensor(PERMUTATIONS))

    def forward(self, prefixes):
        _, state = self.rnn(pack_sequence(prefixes, enforce_sorted=False))
        return self.head(state.transpose(0, 1).flatten(1))

    def rank_probabilities(self, logits):
        indicator = torch.nn.functional.one_hot(self.permutations, 4).to(logits.dtype)
        return torch.einsum('...k,kpr->...pr', logits.softmax(-1), indicator)

    def labels(self, ranks):
        return (ranks[:, None, :] == self.permutations[None, :, :]).all(-1).long().argmax(-1)

    @torch.inference_mode()
    def rewards(self, features, seat, final_rank, rank_rewards=RANK_REWARDS):
        self.eval()
        device = next(self.parameters()).device
        tensor = torch.tensor(features, dtype=torch.float32, device=device)
        prefixes = [tensor[:i + 1] for i in range(len(tensor))]
        probabilities = self.rank_probabilities(self(prefixes))[:, seat]
        points = torch.tensor(rank_rewards, dtype=torch.float32, device=device)
        values = probabilities @ points
        final = points[final_rank - 1].reshape(1)
        rewards = torch.diff(torch.cat((values, final)))
        return rewards.cpu().tolist(), probabilities.cpu().tolist(), values.cpu().tolist()


def load_grp(path: Path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['permutations'] != [list(p) for p in PERMUTATIONS]:
        raise ValueError('GRP permutation convention differs')
    model = GlobalRewardPredictor(**state['config'])
    model.load_state_dict(state['model'])
    return model.eval().requires_grad_(False)
