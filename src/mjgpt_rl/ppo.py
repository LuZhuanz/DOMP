from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import torch
from .model import autocast, critic_inputs, model_inputs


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
    critic_lr: float | None = None
    adaptive_ref_kl: bool = False
    ref_kl_low: float = .02
    ref_kl_high: float = .2


def make_optimizer(model, config):
    return torch.optim.AdamW([
        {'params': model.policy.parameters(), 'lr': config.policy_lr},
        {'params': model.value_head.parameters(), 'lr': config.critic_lr if config.critic_lr is not None else config.value_lr},
    ], weight_decay=config.weight_decay)


def _targets(records, batch, device):
    def padded(name):
        return pad_sequence([torch.as_tensor(getattr(r, name), dtype=torch.float32) for r in records],
                            batch_first=True).to(device)
    return (batch.action_mask.to(device), batch.labels.to(device), padded('old_log_probs'),
            padded('reference_log_probs'), torch.tensor([r.advantage for r in records], device=device),
            torch.tensor([r.target for r in records], device=device))


def _losses(output, targets, config):
    mask, actions, old, ref, advantages, returns = targets
    auto = mask.sum(-1) > 1
    logp = output.logits.float().masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0.)
    probs = logp.exp() * mask
    ratio = (logp - old).gather(1, actions[:, None]).squeeze(1).exp()
    clipped = ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon)
    actor = -torch.minimum(ratio * advantages, clipped * advantages)
    ref_kl = (probs * (logp - ref)).sum(-1)
    entropy = -(probs * logp).sum(-1)
    policy = actor + config.reference_weight * ref_kl - config.entropy_weight * entropy
    old_kl = (old.exp() * mask * (old - logp)).sum(-1)
    return ((policy * auto).sum(), (output.values.float() - returns).square().sum(),
            (old_kl * auto).sum().detach(), (((ratio-1).abs() > config.clip_epsilon) & auto).sum(),
            (entropy * auto).sum().detach(), (ref_kl * auto).sum().detach())


def losses(output, records, config):
    from mjgpt_training.collator import PolicyCollator
    batch = PolicyCollator(pad_id=0, max_length=max(len(r.input_ids) for r in records))([r.sample() for r in records])
    return _losses(output, _targets(records, batch, output.values.device), config)[:5]


@torch.inference_mode()
def rollout_metrics(model, ordered, collator, batch_size, config, deadline):
    device = next(model.parameters()).device
    predictions = []
    sums = torch.zeros(4, device=device)
    active = sum(r.autonomous for r in ordered)
    for offset in range(0, len(ordered), batch_size):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('PPO metrics deadline reached')
        part = ordered[offset:offset + batch_size]
        batch = collator([r.sample() for r in part])
        output = model(**model_inputs(batch, device), **critic_inputs(model, part, device))
        predictions.append(output.values)
        _, _, kl, clip, entropy, ref_kl = _losses(output, _targets(part, batch, device), config)
        sums += torch.stack((kl, clip, entropy, ref_kl))
    values = torch.cat(predictions)
    targets = values.new_tensor([r.target for r in ordered])
    if not values.isfinite().all() or not sums.isfinite().all():
        raise FloatingPointError('nonfinite post-update predictions')
    variance = targets.var(unbiased=False)
    explained = 1 - (targets-values).var(unbiased=False)/variance if variance > 0 else 0.
    kl, clip, entropy, ref_kl = (sums / max(1, active)).tolist()
    return dict(critic_explained_variance=float(explained), old_current_kl=kl,
                clip_fraction=clip, entropy=entropy, ref_kl=ref_kl)


def ppo_update(model, optimizer, records, collator, config, generator, *, value_only=False, deadline=None, aux=None,
               eval_batch_size=None):
    if not records:
        raise ValueError('empty PPO rollout')
    device = next(model.parameters()).device
    model.eval()  # autograd remains enabled; dropout must match the behavior policy
    started = time.perf_counter()
    stats = dict(optimizer_steps=0, records=0, policy_records=0, kl_sum=0., entropy_sum=0.,
                 clip_sum=0., value_sum=0., ref_sum=0., stopped_early=False)
    aux_metrics = []
    original = [p.requires_grad for p in model.policy.parameters()]
    if value_only:
        model.policy.requires_grad_(False)
    ordered = sorted(records, key=lambda r: len(r.input_ids))
    if eval_batch_size is None:
        eval_batch_size = config.microbatch_size
    try:
        for epoch in range(config.epochs):
            epoch_kl, epoch_active = 0., 0
            order = torch.randperm(len(records), generator=generator).tolist()
            for start in range(0, len(order), config.minibatch_size):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('PPO wall time budget reached; round uncommitted')
                minibatch = [records[i] for i in order[start:start + config.minibatch_size]]
                minibatch.sort(key=lambda r: len(r.input_ids))
                active_count = sum(r.autonomous for r in minibatch)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(minibatch), config.microbatch_size):
                    part = minibatch[offset:offset + config.microbatch_size]
                    batch = collator([r.sample() for r in part])
                    output = model(**model_inputs(batch, device), **critic_inputs(model, part, device))
                    policy, value, kl, clip, entropy, ref_kl = _losses(output, _targets(part, batch, device), config)
                    loss = value / len(minibatch) * (1. if value_only else config.value_weight)
                    if active_count and not value_only:
                        loss = loss + policy / active_count
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite PPO loss')
                    loss.backward()
                    n_active = sum(r.autonomous for r in part)
                    old_kl, reference_kl, clipped, ent, mse = torch.stack(
                        (kl, ref_kl, clip, entropy, value.detach())).tolist()
                    epoch_kl += old_kl
                    epoch_active += n_active
                    stats['kl_sum'] += old_kl
                    stats['ref_sum'] += reference_kl
                    stats['entropy_sum'] += ent
                    stats['clip_sum'] += clipped
                    stats['value_sum'] += mse
                    stats['records'] += len(part)
                    stats['policy_records'] += n_active
                if aux is not None and not value_only:
                    metrics = aux.backward(model, collator, device)
                    if metrics:
                        aux_metrics.append(metrics)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm,
                                                      error_if_nonfinite=True)
                optimizer.step()
                stats['optimizer_steps'] += 1
                stats['gradient_norm'] = float(norm)
                if not value_only and epoch_active and epoch_kl / epoch_active > config.target_kl:
                    stats['stopped_early'] = True
                    break
            if not value_only or epoch + 1 == config.epochs:
                stats.update(rollout_metrics(model, ordered, collator, eval_batch_size, config, deadline))
            if not value_only and stats['old_current_kl'] > config.target_kl:
                stats['stopped_early'] = True
            if stats['stopped_early']:
                break
    except (FloatingPointError, RuntimeError) as error:
        if 'part' in locals():
            error.add_note(f'optimizer_step={stats["optimizer_steps"]}, '
                           f'decision_ids={[r.decision_id for r in part]}, '
                           f'targets={[r.target for r in part]}, advantages={[r.advantage for r in part]}')
        raise
    finally:
        for parameter, enabled in zip(model.policy.parameters(), original):
            parameter.requires_grad_(enabled)
    if aux_metrics:
        stats['sft_aux_loss'], stats['sft_aux_top1_acc'] = np.mean(aux_metrics, axis=0).tolist()
    stats['reference_weight'] = config.reference_weight
    stats['seconds'] = time.perf_counter() - started
    stats['samples_per_second'] = stats['records'] / stats['seconds']
    stats['optimizer_steps_per_second'] = stats['optimizer_steps'] / stats['seconds']
    stats['value_mse'] = stats['value_sum'] / stats['records']
    return stats


@torch.inference_mode()
def check_behavior(model, records, collator, tolerance=1e-6):
    device = next(model.parameters()).device
    model.eval()
    error = 0.
    for record in records:
        with autocast(model.precision):
            output = model.policy(**model_inputs(collator([record.sample()]), device))
        logp = output.logits[0, :len(record.action_positions)].float().log_softmax(-1)
        if not logp.isfinite().all():
            raise FloatingPointError('nonfinite behavior log-probability')
        error = max(error, (logp - logp.new_tensor(record.old_log_probs)).abs().max().item())
    if error > tolerance:
        raise ValueError(f'behavior log-prob mismatch: {error} > {tolerance}')
    return error
