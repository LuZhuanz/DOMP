from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn

INPUT_NAMES = ('input_ids', 'attention_mask', 'choice_positions', 'action_positions', 'action_mask')


@dataclass
class ActorCriticOutput:
    logits: torch.Tensor
    values: torch.Tensor


class MahjongActorCritic(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.value_head = nn.Linear(policy.config.hidden_size, 1)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids, attention_mask, choice_positions, action_positions, action_mask):
        state, actions = self.policy.encode_policy_features(
            input_ids, attention_mask, choice_positions, action_positions)
        return ActorCriticOutput(self.policy.score_actions(state, actions, action_mask),
                                 self.value_head(state).squeeze(-1))


def model_inputs(batch, device):
    return {name: getattr(batch, name).to(device) for name in INPUT_NAMES}
