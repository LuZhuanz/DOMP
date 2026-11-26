from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path
import random
import shutil
import time
import traceback
import torch

from mjgpt_training.collator import PolicyCollator
from .checkpoint import (load_actor, load_sft, resolve_checkpoint, restore_checkpoint,
                         retain_checkpoints, save_checkpoint, write_json)
from .collector import CollectionConfig, collect_rollout
from .evaluate import evaluate_checkpoint, paired_bootstrap
from .grp import load_grp
from .model import model_inputs
from .ppo import PPOConfig, check_behavior, make_optimizer, ppo_update
from .trajectory import Decision, compute_returns


@dataclass
class RLConfig:
    sft_run: str
    output_dir: str
    sft_step: int | None = None
    grp_checkpoint: str | None = None
    reward_mode: str = 'grp'
    device: str = 'cpu'
    seed: int = 43
    rounds: int = 5
    wall_seconds: float = 21600.
    gamma: float = 1.
    gae_lambda: float = .95
    warmup_epochs: int = 4
    warmup_lr: float = .001
    development_seed_start: int = 2000000
    development_seed_count: int = 100
    confirmation_seed_start: int = 3000000
    confirmation_seed_count: int = 200
    minimum_free_bytes: int = 8 * 1024 ** 3
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value['collection'] = CollectionConfig(**value.get('collection', {}))
        value['ppo'] = PPOConfig(**value.get('ppo', {}))
        config = cls(**value)
        if config.reward_mode not in ('grp', 'terminal'):
            raise ValueError('reward_mode must be grp or terminal')
        if config.reward_mode == 'grp' and not config.grp_checkpoint:
            raise ValueError('GRP mode requires a trained grp_checkpoint')
        if config.gamma != 1.:
            raise ValueError('hanchan rank objective requires gamma=1')
        if not 0 <= config.gae_lambda <= 1:
            raise ValueError('GAE lambda must be in [0, 1]')
        if config.collection.parallel_envs < 1 or config.collection.inference_batch < 1:
            raise ValueError('positive collection concurrency required')
        if config.collection.max_games > 512 or config.collection.max_games < 4:
            raise ValueError('max_games must be in [4,512]')
        if config.rounds < 1 or config.development_seed_count < 1:
            raise ValueError('positive rounds and development seed count required')
        if config.ppo.epochs < 1 or config.warmup_epochs < 1:
            raise ValueError('positive PPO and value warmup epochs required')
        if config.ppo.microbatch_size < 1 or config.ppo.minibatch_size < 1:
            raise ValueError('positive minibatch sizes required')
        return config


def _load(config):
    model, vocab = load_sft(Path(config.sft_run), config.sft_step, device=config.device)
    reference = copy.deepcopy(model.policy).requires_grad_(False).eval()
    grp = load_grp(Path(config.grp_checkpoint)) if config.reward_mode == 'grp' else None
    return model, vocab, reference, grp


def prepare(config, *, probe_games=0):
    """Read-only model preparation; optional rollout has no optimizer updates."""
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'pointers.json').exists() or (root / 'rl_config.json').exists():
        raise FileExistsError('use a new output directory for prepare')
    torch.manual_seed(config.seed)
    model, vocab, reference, grp = _load(config)
    collator = PolicyCollator(pad_id=vocab.pad_id, max_length=model.policy.config.max_position_embeddings)
    # Synthetic dynamic-action probe verifies feature sharing and frozen behavior probabilities.
    tokens = [vocab.token_to_id[vocab.bos_token], vocab.token_to_id[vocab.choice_token]]
    record = Decision(tokens, 1, [0, 1], 0, [], [], 0., 0, 0, ['probe0', 'probe1'], 'probe')
    batch = model_inputs(collator([record.sample()]), config.device)
    with torch.inference_mode():
        output = model(**batch)
        policy_output = model.policy(**batch)
        if not torch.equal(output.logits, policy_output.logits):
            raise ValueError('actor-critic altered policy logits')
        record.old_log_probs = output.logits[0].log_softmax(-1).tolist()
    error = check_behavior(model, [record], collator,
                           tolerance=1e-5 if str(config.device).startswith('cuda') else 1e-6)
    free = shutil.disk_usage(root).free
    engine = importlib.util.find_spec('riichienv') is not None
    report = dict(training_started=False, optimizer_updates=0, engine_available=engine,
                  free_bytes=free, required_free_bytes=config.minimum_free_bytes,
                  policy_parameters=sum(p.numel() for p in model.policy.parameters()),
                  behavior_log_prob_error=error, real_engine_probe=False,
                  reward_mode=config.reward_mode, device=config.device)
    if probe_games:
        if not engine:
            raise RuntimeError('install the inference extra before engine preparation')
        probe = copy.deepcopy(config.collection)
        probe.min_games, probe.min_decisions = max(4, probe_games), 1
        probe.max_games = max(4, ((probe_games + 3) // 4) * 4)
        episodes, stats = collect_rollout(model, vocab, reference, [], config=probe,
                      output_dir=root / 'prepare_rollout', rollout_id=900, policy_version=0, grp=grp)
        records = compute_returns(episodes, config.gamma, config.gae_lambda)
        report['real_engine_probe'] = True
        report['collection'] = stats
        report['behavior_log_prob_error'] = check_behavior(model, records[:32], collator,
                              tolerance=1e-5 if str(config.device).startswith('cuda') else 1e-6)
    if str(config.device).startswith('cuda'):
        report['peak_cuda_bytes'] = torch.cuda.max_memory_allocated(config.device)
    report['estimated_checkpoint_bytes'] = sum(p.numel() * p.element_size() for p in model.parameters()) * 3
    report['ready'] = engine and free >= config.minimum_free_bytes and report['real_engine_probe']
    write_json(root / 'prepared_config.json', asdict(config))
    write_json(root / 'prepare.json', report)
    return report


def _append(root, row):
    with (root / 'train.log.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def _archive_history(root, model, vocab, round_number, state):
    directory = root / 'history' / f'actor_{round_number:04d}'
    directory.mkdir(parents=True)
    torch.save(model.policy.state_dict(), directory / 'model.pt')
    write_json(directory / 'model_config.json', asdict(model.policy.config))
    vocab.save(directory / 'vocab.json')
    state['history'] = (state['history'] + [str(directory.resolve())])[-2:]


def _cleanup(root, state, config=None):
    retain_checkpoints(root)
    for directory in (root / 'history').glob('actor_*'):
        if str(directory.resolve()) not in state['history']:
            shutil.rmtree(directory)
    # Keep at most the configured number of replay games across the entire run.
    if config is not None:
        games = list((root / 'evaluation').glob('*/games/*'))
        games += list((root / 'replays').glob('games/*'))
        # Prefer GRP diagnostics and recent evaluations; summaries remain for all rounds.
        games.sort(key=lambda p: (p.parent.parent.name == 'replays', p.stat().st_mtime), reverse=True)
        used = 0
        kept = 0
        for directory in games:
            size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
            if kept >= config.collection.keep_replays or used + size > config.collection.replay_bytes:
                shutil.rmtree(directory)
            else:
                used += size
                kept += 1
        from .report import render_evaluation
        for directory in (root / 'evaluation').glob('*'):
            if (directory / 'evaluation.json').exists():
                render_evaluation(directory, json.loads((directory / 'results.json').read_text()),
                                  json.loads((directory / 'evaluation.json').read_text()))
    for directory in (root / 'rollouts').glob('*'):
        if directory.is_dir():
            shutil.rmtree(directory)


def train(config, *, resume=False):
    root = Path(config.output_dir)
    bootstrap_retry = resume and not (root / 'pointers.json').exists()
    if bootstrap_retry:
        if json.loads((root / 'rl_config.json').read_text()) != asdict(config):
            raise ValueError('resume configuration differs from initial run')
        resume = False
    if not resume:
        report = json.loads((root / 'prepare.json').read_text())
        prepared = json.loads((root / 'prepared_config.json').read_text())
        if not report['ready'] or prepared != asdict(config):
            raise ValueError('matching ready prepare with real engine probe required before train')
        if (root / 'pointers.json').exists() or ((root / 'rl_config.json').exists() and not bootstrap_retry):
            raise FileExistsError('run exists; explicitly use --resume')
    else:
        if json.loads((root / 'rl_config.json').read_text()) != asdict(config):
            raise ValueError('resume configuration differs from committed run')
    if shutil.disk_usage(root).free < config.minimum_free_bytes:
        raise OSError('insufficient storage for RL trial')
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model, vocab, reference, grp = _load(config)
    optimizer = make_optimizer(model, config.ppo)
    generator = torch.Generator().manual_seed(config.seed)
    collator = PolicyCollator(pad_id=vocab.pad_id, max_length=model.policy.config.max_position_embeddings)
    state = dict(completed_rounds=0, rollout_id=0, policy_version=0, warmup_complete=False,
                 history=[], best_key=None, regressions=0, total_games=0, total_decisions=0,
                 optimizer_steps=0, elapsed_seconds=0.)
    if resume:
        state = restore_checkpoint(root, model, optimizer, generator)
        # Logs and uncommitted output are transactional with the last checkpoint boundary.
        log = root / 'train.log.jsonl'
        if log.exists():
            rows = [json.loads(s) for s in log.read_text().splitlines()]
            log.write_text(''.join(json.dumps(r) + '\n' for r in rows
                           if r.get('rollout_id', 0) <= state['rollout_id']))
        _cleanup(root, state, config)
    else:
        write_json(root / 'rl_config.json', asdict(config))
    session_start = time.monotonic()
    previous_elapsed = state['elapsed_seconds']
    if (root / 'interrupted.json').exists():
        interruption = json.loads((root / 'interrupted.json').read_text())
        previous_elapsed = max(previous_elapsed, interruption.get('elapsed_seconds', 0.))
    deadline = session_start + max(0., config.wall_seconds - previous_elapsed)
    seeds = list(range(config.development_seed_start,
                       config.development_seed_start + config.development_seed_count))
    def evaluation(label):
        directory = root / 'evaluation' / label
        if directory.exists():
            shutil.rmtree(directory)  # uncommitted retry only, under this run
        reference.to(config.device)
        return evaluate_checkpoint(model, vocab, reference, seeds=seeds, output_dir=directory,
                    parallel_envs=config.collection.parallel_envs,
                    inference_batch=config.collection.inference_batch, deadline=deadline,
                    replay_limit=config.collection.keep_replays)
    if not resume:
        try:
            baseline_rows, baseline = evaluation('baseline')
        except (TimeoutError, KeyboardInterrupt) as error:
            write_json(root / 'interrupted.json', dict(reason=str(error), resume_from=None,
                       stage='baseline', partial_round_committed=False,
                       elapsed_seconds=previous_elapsed + time.monotonic() - session_start))
            return None
        state['best_key'] = [baseline['average_rank'], -baseline['average_net_score'], 0]
        _append(root, dict(round=0, evaluation=baseline, stage='baseline'))
        state['elapsed_seconds'] = time.monotonic() - session_start
        save_checkpoint(root, model, vocab, optimizer, state, asdict(config), generator, best=True)
    baseline_rows = json.loads((root / 'evaluation' / 'baseline' / 'results.json').read_text())
    baseline_rank = json.loads((root / 'evaluation' / 'baseline' / 'evaluation.json').read_text())['average_rank']
    try:
        while state['completed_rounds'] < config.rounds:
            if time.monotonic() >= deadline:
                raise TimeoutError('trial budget exhausted')
            rollout_path = root / 'rollouts' / f"rollout_{state['rollout_id']:04d}"
            rollout_path.parent.mkdir(parents=True, exist_ok=True)
            if rollout_path.exists():
                shutil.rmtree(rollout_path)
            history = [(load_actor(Path(p), device=config.device)[0], Path(p).name) for p in state['history']]
            reference.to(config.device)
            episodes, collection = collect_rollout(model, vocab, reference, history,
                         config=config.collection, output_dir=rollout_path,
                         rollout_id=state['rollout_id'], policy_version=state['policy_version'], grp=grp,
                         deadline=deadline)
            del history
            records = compute_returns(episodes, config.gamma, config.gae_lambda)
            reference.to('cpu')
            if not state['warmup_complete']:
                warmup = copy.deepcopy(config.ppo)
                warmup.epochs = config.warmup_epochs
                warm_optimizer = torch.optim.AdamW(model.value_head.parameters(), lr=config.warmup_lr)
                update = ppo_update(model, warm_optimizer, records, collator, warmup, generator,
                                    value_only=True, deadline=deadline)
                state['warmup_complete'] = True
                stage = 'value_warmup'
            else:
                update = ppo_update(model, optimizer, records, collator, config.ppo, generator, deadline=deadline)
                stage = 'ppo'
                state['completed_rounds'] += 1
                state['policy_version'] += 1
            state['rollout_id'] += 1
            state['total_games'] += collection['games']
            state['total_decisions'] += collection['decisions']
            state['optimizer_steps'] += update['optimizer_steps']
            row = dict(round=state['completed_rounds'], rollout_id=state['rollout_id'], stage=stage, collection=collection, update=update)
            best = False
            if stage == 'ppo':
                rows, metrics = evaluation(f"round_{state['completed_rounds']:04d}")
                metrics['paired_vs_sft'] = paired_bootstrap(rows, baseline_rows)
                row['evaluation'] = metrics
                key = [metrics['average_rank'], -metrics['average_net_score'], state['completed_rounds']]
                best = key < state['best_key']
                if best:
                    state['best_key'] = key
                    _archive_history(root, model, vocab, state['completed_rounds'], state)
                state['regressions'] = state['regressions'] + 1 if metrics['average_rank'] >= baseline_rank + .1 else 0
            state['elapsed_seconds'] = previous_elapsed + time.monotonic() - session_start
            # Preserve reward diagnostics before deleting the large active rollout.
            if (rollout_path / 'index.html').exists():
                replay_dir = root / 'replays'
                if replay_dir.exists():
                    shutil.rmtree(replay_dir)
                shutil.copytree(rollout_path, replay_dir, ignore=shutil.ignore_patterns('rollout.pt'))
            _append(root, row)
            save_checkpoint(root, model, vocab, optimizer, state, asdict(config), generator, best=best)
            _cleanup(root, state, config)
            from .report import render_training
            render_training(root)
            if state['regressions'] >= 2:
                break
    except (TimeoutError, KeyboardInterrupt) as error:
        write_json(root / 'interrupted.json', dict(reason=str(error),
                   resume_from=str(resolve_checkpoint(root)), partial_round_committed=False,
                   elapsed_seconds=previous_elapsed + time.monotonic() - session_start))
    except Exception as error:
        write_json(root / 'failure.json', dict(reason=str(error), traceback=traceback.format_exc(),
                   partial_round_committed=False, rollout_id=state['rollout_id'],
                   elapsed_seconds=previous_elapsed + time.monotonic() - session_start))
        raise
    return resolve_checkpoint(root, 'best')
