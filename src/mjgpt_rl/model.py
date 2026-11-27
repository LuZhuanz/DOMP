from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


def resolve_precision(device, requested):
    if requested not in ('auto', 'fp32', 'bf16'):
        raise ValueError(f'unknown precision {requested}')
    cuda = torch.device(device).type == 'cuda'
    supported = cuda and torch.cuda.get_device_capability(device)[0] >= 8
    if requested == 'bf16' and not supported:
        raise ValueError('bf16 requires an Ampere or newer CUDA device')
    bf16 = supported and requested != 'fp32'
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = bf16
    return 'bf16' if bf16 else 'fp32'


def autocast(precision):
    return torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bf16' else nullcontext()


@dataclass
class CriticConfig:
    mode: str = 'shared_head'
    oracle_dim: int = 288
    oracle_hidden: int = 256
    mlp_hidden: int = 512
    warmup_epochs: int = 5
    warmup_lr: float = .001
    warmup_min_games: int = 256


@dataclass
class ActorCriticOutput:
    logits: torch.Tensor
    values: torch.Tensor


def layer(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.SiLU())


class PrivilegedValue(nn.Module):
    def __init__(self, visible, config):
        super().__init__()
        hidden = config.mlp_hidden
        self.oracle = nn.Sequential(layer(config.oracle_dim, config.oracle_hidden),
                                    layer(config.oracle_hidden, config.oracle_hidden))
        self.project = layer(visible + config.oracle_hidden, hidden)
        self.residual = nn.Sequential(layer(hidden, hidden), nn.Linear(hidden, hidden))
        self.out = nn.Linear(hidden, 1)

    def forward(self, state, oracle):
        features = self.project(torch.cat((state.detach().float(), self.oracle(oracle.float())), dim=-1))
        return self.out(features + self.residual(features))


class MahjongActorCritic(nn.Module):
    def __init__(self, policy, critic=None, precision='fp32'):
        super().__init__()
        self.policy = policy
        self.critic_config = critic or CriticConfig()
        self.precision = precision
        if self.critic_config.mode == 'detached_privileged':
            self.value_head = PrivilegedValue(policy.config.hidden_size, self.critic_config)
            final = self.value_head.out
        elif self.critic_config.mode == 'shared_head':
            final = self.value_head = nn.Linear(policy.config.hidden_size, 1)
        else:
            raise ValueError(f'unknown critic mode {self.critic_config.mode}')
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, input_ids, attention_mask, choice_positions, action_positions, action_mask, z_oracle=None):
        with autocast(self.precision):
            state, actions = self.policy.encode_policy_features(
                input_ids, attention_mask, choice_positions, action_positions)
            logits = self.policy.score_actions(state, actions, action_mask)
        if self.critic_config.mode == 'detached_privileged':
            value = self.value_head(state, z_oracle)
        else:
            value = self.value_head(state.float())
        return ActorCriticOutput(logits.float(), value.squeeze(-1))


def model_inputs(batch, device):
    return batch.policy_inputs(device)


def critic_inputs(model, records, device):
    if model.critic_config.mode == 'shared_head':
        return {}
    return dict(z_oracle=torch.from_numpy(np.stack([r.z_oracle for r in records])).to(device))
