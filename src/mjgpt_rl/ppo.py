from __future__ import annotations

from dataclasses import dataclass
import time
import torch
from .model import model_inputs


@dataclass
class PPOConfig:
    epochs: int = 2
    minibatch_size: int = 32
    microbatch_size: int = 4
    policy_lr: float = 1e-5
    value_lr: float = 1e-4
    weight_decay: float = .01
    clip_epsilon: float = .2
    value_weight: float = .5
    reference_weight: float = .02
    entropy_weight: float = .005
    max_grad_norm: float = 1.
    target_kl: float = .02


def make_optimizer(model, config):
    return torch.optim.AdamW([
        {'params': model.policy.parameters(), 'lr': config.policy_lr},
        {'params': model.value_head.parameters(), 'lr': config.value_lr},
    ], weight_decay=config.weight_decay)


def losses(output, records, config):
    """Per-record losses; slices exclude padding before any probability arithmetic."""
    policy, value, kls, clips, entropies = [], [], [], [], []
    for i, record in enumerate(records):
        value.append((output.values[i] - record.target).square())
        if not record.autonomous:
            continue
        logp = output.logits[i, :len(record.action_positions)].log_softmax(-1)
        old = logp.new_tensor(record.old_log_probs)
        ref = logp.new_tensor(record.reference_log_probs)
        ratio = (logp[record.action] - old[record.action]).exp()
        advantage = logp.new_tensor(record.advantage)
        actor = -torch.minimum(ratio * advantage,
                               ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantage)
        reference_kl = (logp.exp() * (logp - ref)).sum()
        entropy = -(logp.exp() * logp).sum()
        policy.append(actor + config.reference_weight * reference_kl - config.entropy_weight * entropy)
        kls.append((old.exp() * (old - logp)).sum().detach())
        clips.append(((ratio - 1).abs() > config.clip_epsilon).float().detach())
        entropies.append(entropy.detach())
    zero = output.values.sum() * 0
    return (torch.stack(policy).sum() if policy else zero, torch.stack(value).sum(),
            sum(kls, zero.detach()), sum(clips, zero.detach()), sum(entropies, zero.detach()))


def ppo_update(model, optimizer, records, collator, config, generator, *, value_only=False, deadline=None):
    if not records:
        raise ValueError('empty PPO rollout')
    device = next(model.parameters()).device
    model.eval()  # autograd remains enabled; dropout must match the behavior policy
    started = time.perf_counter()
    stats = dict(optimizer_steps=0, records=0, policy_records=0, kl_sum=0., entropy_sum=0.,
                 clip_sum=0., value_sum=0., stopped_early=False)
    original = [p.requires_grad for p in model.policy.parameters()]
    if value_only:
        model.policy.requires_grad_(False)
    try:
        for _ in range(config.epochs):
            epoch_kl, epoch_active = 0., 0
            order = torch.randperm(len(records), generator=generator).tolist()
            for start in range(0, len(order), config.minibatch_size):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('PPO wall time budget reached; round uncommitted')
                minibatch = [records[i] for i in order[start:start + config.minibatch_size]]
                active_count = sum(r.autonomous for r in minibatch)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(minibatch), config.microbatch_size):
                    part = minibatch[offset:offset + config.microbatch_size]
                    output = model(**model_inputs(collator([r.sample() for r in part]), device))
                    policy, value, kl, clip, entropy = losses(output, part, config)
                    loss = value / len(minibatch) * (1. if value_only else config.value_weight)
                    if active_count and not value_only:
                        loss = loss + policy / active_count
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite PPO loss')
                    loss.backward()
                    n_active = sum(r.autonomous for r in part)
                    epoch_kl += kl.item()
                    epoch_active += n_active
                    stats['kl_sum'] += kl.item()
                    stats['entropy_sum'] += entropy.item()
                    stats['clip_sum'] += clip.item()
                    stats['value_sum'] += value.item()
                    stats['records'] += len(part)
                    stats['policy_records'] += n_active
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm,
                                                      error_if_nonfinite=True)
                optimizer.step()
                stats['optimizer_steps'] += 1
                stats['gradient_norm'] = float(norm)
                if not value_only and epoch_active and epoch_kl / epoch_active > config.target_kl:
                    stats['stopped_early'] = True
                    break
            if stats['stopped_early']:
                break
    finally:
        for parameter, enabled in zip(model.policy.parameters(), original):
            parameter.requires_grad_(enabled)
    stats['seconds'] = time.perf_counter() - started
    stats['samples_per_second'] = stats['records'] / stats['seconds']
    stats['old_current_kl'] = stats['kl_sum'] / max(1, stats['policy_records'])
    stats['entropy'] = stats['entropy_sum'] / max(1, stats['policy_records'])
    stats['clip_fraction'] = stats['clip_sum'] / max(1, stats['policy_records'])
    stats['value_mse'] = stats['value_sum'] / stats['records']
    return stats


@torch.inference_mode()
def check_behavior(model, records, collator, tolerance=1e-6):
    device = next(model.parameters()).device
    model.eval()
    error = 0.
    for record in records:
        output = model(**model_inputs(collator([record.sample()]), device))
        logp = output.logits[0, :len(record.action_positions)].log_softmax(-1)
        error = max(error, (logp - logp.new_tensor(record.old_log_probs)).abs().max().item())
    if error > tolerance:
        raise ValueError(f'behavior log-prob mismatch: {error} > {tolerance}')
    return error
