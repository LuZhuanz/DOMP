from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil
import signal
from threading import current_thread, main_thread
import time
import traceback
import torch

from mjgpt_training.collator import PolicyCollator
from .checkpoint import (load_actor, load_sft, resolve_checkpoint, restore_checkpoint,
                         retain_checkpoints, save_checkpoint, write_json)
from .collector import CollectionConfig, collect_rollout
from .evaluate import evaluate_checkpoint, paired_bootstrap, summarize_evaluation
from .grp import RANK_REWARDS, load_grp
from .fast_collector import collect_fast, OpponentConfig
from .sft_aux import AuxConfig, AuxiliaryStream
from .model import CriticConfig, autocast, model_inputs, resolve_precision
from .ppo import PPOConfig, check_behavior, make_optimizer, ppo_update
from .trajectory import Decision, compute_returns


@dataclass
class EvaluationConfig:
    fast_every_rounds: int = 4
    fast_seed_count: int = 30
    full_every_rounds: int = 12
    full_seed_count: int = 100
    milestone_every_rounds: int = 10
    development_seed_start: int = 2000000
    confirmation_seed_start: int = 3000000
    confirmation_seed_count: int = 200
    selection_metric: str = 'combined'


@dataclass
class RLConfig:
    sft_run: str
    output_dir: str
    sft_step: int | None = None
    grp_checkpoint: str | None = None
    reward_mode: str = 'grp'
    rank_rewards: list[float] | None = None
    device: str = 'cpu'
    seed: int = 43
    precision: str = "auto"
    behavior_tolerance: float | None = None
    rounds: int | None = 5
    wall_seconds: float | None = 21600.
    gamma: float = 1.
    gae_lambda: float = .95
    warmup_epochs: int = 4
    warmup_lr: float = .001
    development_seed_start: int = 2000000
    development_seed_count: int = 100
    confirmation_seed_start: int = 3000000
    confirmation_seed_count: int = 200
    minimum_free_bytes: int = 8 * 1024 ** 3
    critic: CriticConfig = field(default_factory=CriticConfig)
    opponents: OpponentConfig = field(default_factory=OpponentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    sft_aux: AuxConfig = field(default_factory=AuxConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        if 'max_rounds' in value:
            value['rounds'] = value.pop('max_rounds')
        for key, cls_ in [('critic', CriticConfig), ('opponents', OpponentConfig),
                          ('evaluation', EvaluationConfig), ('sft_aux', AuxConfig)]:
            value[key] = cls_(**value.get(key, {}))
        value['collection'] = CollectionConfig(**value.get('collection', {}))
        value['ppo'] = PPOConfig(**value.get('ppo', {}))
        config = cls(**value)
        if config.reward_mode not in ('grp', 'terminal'):
            raise ValueError('reward_mode must be grp or terminal')
        if config.rank_rewards is not None:
            rewards = [float(x) for x in config.rank_rewards]
            if len(rewards) != 4 or not all(math.isfinite(x) for x in rewards) or not (rewards[0] > rewards[1] > rewards[2] > rewards[3]):
                raise ValueError('rank_rewards must be 4 strictly decreasing finite numbers')
            config.rank_rewards = rewards
        if config.evaluation.selection_metric not in ('combined', 'sft', 'sft_reward'):
            raise ValueError('selection_metric must be combined, sft, or sft_reward')
        if config.reward_mode == 'grp' and not config.grp_checkpoint:
            raise ValueError('GRP mode requires a trained grp_checkpoint')
        if config.gamma != 1.:
            raise ValueError('hanchan rank objective requires gamma=1')
        if not 0 <= config.gae_lambda <= 1:
            raise ValueError('GAE lambda must be in [0, 1]')
        if config.collection.parallel_envs < 1 or config.collection.inference_batch < 1:
            raise ValueError('positive collection concurrency required')
        if config.collection.env_workers:
            c, o, e = config.collection, config.opponents, config.evaluation
            if min(c.env_workers, c.envs_per_worker, c.offline_batch, c.min_games) < 1 or c.min_games > c.max_games:
                raise ValueError('invalid collection size')
            if not 1 <= config.critic.warmup_min_games <= c.max_games or config.critic.warmup_epochs < 1:
                raise ValueError('warmup needs positive epochs and a game count within max_games')
            aux = config.sft_aux
            if aux.enabled and aux.weight and (not aux.inputs or min(aux.batch_size, aux.every_optimizer_steps) < 1):
                raise ValueError('auxiliary training requires inputs and positive batch size and step interval')
            if config.critic.mode == 'detached_privileged' and config.critic.oracle_dim != 288:
                raise ValueError('oracle_dim must be 288')
            weights = [o.selfplay_4seat_ratio, o.sft_ratio, o.history_ratio]
            if min(weights) < 0 or abs(sum(weights)-1) > 1e-6 or o.non_selfplay_learner_seats not in (1, 2) or o.history_pool_size < 1:
                raise ValueError('invalid opponent mixture')
            if min(e.fast_every_rounds, e.fast_seed_count, e.full_every_rounds, e.milestone_every_rounds) < 1 or e.fast_seed_count > e.full_seed_count:
                raise ValueError('invalid evaluation schedule')
            config.development_seed_start, config.development_seed_count = e.development_seed_start, e.full_seed_count
            config.confirmation_seed_start, config.confirmation_seed_count = e.confirmation_seed_start, e.confirmation_seed_count
            if not (e.development_seed_start + e.full_seed_count <= e.confirmation_seed_start or
                    e.confirmation_seed_start + e.confirmation_seed_count <= e.development_seed_start):
                raise ValueError('development and confirmation seeds overlap')
        elif config.critic.mode != 'shared_head' or config.sft_aux.enabled:
            raise ValueError('privileged critic and auxiliary training require env_workers > 0')
        elif config.collection.max_games > 512 or config.collection.max_games < 4:
            raise ValueError('max_games must be in [4,512]')
        if (config.rounds is not None and config.rounds < 1) or config.development_seed_count < 1:
            raise ValueError('positive rounds and development seed count required')
        if config.ppo.epochs < 1 or config.warmup_epochs < 1:
            raise ValueError('positive PPO and value warmup epochs required')
        if config.ppo.microbatch_size < 1 or config.ppo.minibatch_size < 1:
            raise ValueError('positive minibatch sizes required')
        return config


def _load(config):
    precision = resolve_precision(config.device, config.precision)
    model, vocab = load_sft(Path(config.sft_run), config.sft_step, device=config.device,
                            critic=config.critic, precision=precision)
    reference = copy.deepcopy(model.policy).requires_grad_(False).eval()
    if config.collection.env_workers:
        reference.cpu()
    grp = load_grp(Path(config.grp_checkpoint)) if config.reward_mode == 'grp' else None
    return model, vocab, reference, grp


def _tolerance(config, model):
    if config.behavior_tolerance is not None:
        return config.behavior_tolerance
    if model.precision == 'bf16':
        return .0625
    return 1e-4 if torch.device(config.device).type == 'cuda' else 1e-5


def _rank_rewards(config):
    return tuple(config.rank_rewards) if config.rank_rewards is not None else RANK_REWARDS


def _selection(summary, metric, rank_rewards, number):
    if metric == 'combined':
        return [summary['average_rank'], -summary['average_net_score'], number], summary['average_rank']
    sft = summary['opponents']['sft']
    if metric == 'sft':
        return [sft['average_rank'], -sft['average_net_score'], number], sft['average_rank']
    expected = float(sum(rate * weight for rate, weight in zip(sft['rank_rates'], rank_rewards)))
    return [-expected, sft['average_rank'], -sft['average_net_score'], number], sft['average_rank']


def _collect(config, model, vocab, reference, history, *, collection, history_ranks=None, **kwargs):
    rank_rewards = _rank_rewards(config)
    if collection.env_workers:
        return collect_fast(model, vocab, reference, history, config=collection, opponents=config.opponents,
                            seed=config.seed, history_ranks=history_ranks, tolerance=_tolerance(config, model),
                            rank_rewards=rank_rewards, **kwargs)
    return collect_rollout(model, vocab, reference, history, config=collection, rank_rewards=rank_rewards, **kwargs)


def prepare(config, *, probe_games=0):
    """Probe disposable models. Only timing, replay and readiness artifacts are saved."""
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
        oracle = dict(z_oracle=torch.zeros(1, 288, device=config.device)) if config.critic.mode == 'detached_privileged' else {}
        output = model(**batch, **oracle)
        with autocast(model.precision):
            policy_output = model.policy(**batch)
        if not torch.equal(output.logits, policy_output.logits):
            raise ValueError('actor-critic altered policy logits')
        record.old_log_probs = output.logits[0].log_softmax(-1).tolist()
    error = check_behavior(model, [record], collator,
                           tolerance=_tolerance(config, model))
    free = shutil.disk_usage(root).free
    engine = importlib.util.find_spec('riichienv') is not None
    report = dict(training_started=False, optimizer_updates=0, engine_available=engine,
                  free_bytes=free, required_free_bytes=config.minimum_free_bytes,
                  policy_parameters=sum(p.numel() for p in model.policy.parameters()),
                  behavior_log_prob_error=error, real_engine_probe=False,
                  reward_mode=config.reward_mode, device=config.device, precision=model.precision)
    aux = None
    if probe_games:
        if not engine:
            raise RuntimeError('install the inference extra before engine preparation')
        probe = copy.deepcopy(config.collection)
        probe.min_games, probe.min_decisions = max(4, probe_games), 1
        probe.max_games = max(4, ((probe_games + 3) // 4) * 4)
        if config.sft_aux.enabled and config.sft_aux.weight:
            # Include auxiliary gradients even if the probe is shorter than the normal step interval.
            aux = AuxiliaryStream(config.sft_aux, vocab, config.seed,
                                  step=config.sft_aux.every_optimizer_steps - 1)
        episodes, stats = _collect(config, model, vocab, reference, [], collection=probe,
                      output_dir=root / 'prepare_rollout', rollout_id=900, policy_version=0, grp=grp)
        records = compute_returns(episodes, config.gamma, config.gae_lambda)
        if probe.env_workers:
            # Exercise real forward/backward/Adam memory on this disposable in-memory copy.
            probe_ppo = copy.copy(config.ppo)
            probe_ppo.epochs = 1
            sample = random.Random(config.seed).sample(records, min(len(records), 3 * probe_ppo.minibatch_size))
            update = ppo_update(model, make_optimizer(model, probe_ppo), sample,
                                collator, probe_ppo, torch.Generator().manual_seed(config.seed),
                                aux=aux, eval_batch_size=probe.offline_batch)
            report['probe_update'] = update
            report['optimizer_updates'] = update['optimizer_steps']
        report['real_engine_probe'] = True
        report['collection'] = stats
        report['behavior_log_prob_error'] = (stats['behavior_log_prob_error'] if probe.env_workers else
                check_behavior(model, records[:32], collator, tolerance=_tolerance(config, model)))
    if str(config.device).startswith('cuda'):
        report['peak_cuda_bytes'] = torch.cuda.max_memory_allocated(config.device)
    report['estimated_checkpoint_bytes'] = sum(p.numel() * p.element_size() for p in model.parameters()) * 3
    report['ready'] = engine and free >= config.minimum_free_bytes and report['real_engine_probe']
    if report['ready'] and aux is not None and aux.files is not None:
        report['sft_aux_manifest'] = 'sft_aux_files.txt'
        aux.save_manifest(root / report['sft_aux_manifest'])
    write_json(root / 'prepared_config.json', asdict(config))
    write_json(root / 'prepare.json', report)
    return report


def _append(root, row):
    with (root / 'train.log.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def _archive_history(root, model, vocab, round_number, state, capacity=2):
    directory = root / 'history' / f'actor_{round_number:04d}'
    directory.mkdir(parents=True)
    torch.save(model.policy.state_dict(), directory / 'model.pt')
    write_json(directory / 'model_config.json', asdict(model.policy.config))
    vocab.save(directory / 'vocab.json')
    history = state['history']
    history.append(str(directory.resolve()))
    if len(history) > capacity:
        if capacity <= 2:
            history.pop(0)
        else:
            rounds = [int(Path(p).name.split('_')[-1]) for p in history]
            index = min(range(1, len(history)-1), key=lambda i: rounds[i+1]-rounds[i-1])
            history.pop(index)
    if 'history_ranks' in state:
        state['history_ranks'] = {p: r for p, r in state['history_ranks'].items() if p in history}
    return directory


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
        changed = set()
        for directory in games:
            size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
            if kept >= config.collection.keep_replays or used + size > config.collection.replay_bytes:
                changed.add(directory.parent.parent)
                shutil.rmtree(directory)
            else:
                used += size
                kept += 1
        from .report import render_evaluation
        for directory in changed:
            if (directory / 'evaluation.json').exists():
                render_evaluation(directory, json.loads((directory / 'results.json').read_text()),
                                  json.loads((directory / 'evaluation.json').read_text()))
    for directory in (root / 'rollouts').glob('*'):
        if directory.is_dir():
            shutil.rmtree(directory)


def train(config, *, resume=False):
    def interrupt(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)
    main = current_thread() is main_thread()
    if main:
        previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        return _train(config, resume=resume)
    except KeyboardInterrupt as error:
        root = Path(config.output_dir)
        latest = resolve_checkpoint(root) if (root / 'pointers.json').exists() else None
        write_json(root / 'interrupted.json', dict(reason=str(error), partial_round_committed=False,
                   resume_from=str(latest) if latest else None))
        return resolve_checkpoint(root, 'best') if latest else None
    finally:
        if main:
            signal.signal(signal.SIGTERM, previous)


def _train(config, *, resume=False):
    root = Path(config.output_dir)
    fast = bool(config.collection.env_workers)
    bootstrap_retry = resume and not (root / 'pointers.json').exists()
    if bootstrap_retry:
        initial = root / 'rl_config.json'
        if initial.exists() and asdict(RLConfig.from_dict(json.loads(initial.read_text()))) != asdict(config):
            raise ValueError('resume configuration differs from initial run')
        # A signal may land after renaming the first generation and before publishing the pointer.
        for directory in (root / 'checkpoints').glob('round_0000_rollout_0000*'):
            shutil.rmtree(directory)
        (root / 'train.log.jsonl').unlink(missing_ok=True)
        resume = False
    if not resume:
        report = json.loads((root / 'prepare.json').read_text())
        prepared = json.loads((root / 'prepared_config.json').read_text())
        if not report['ready'] or asdict(RLConfig.from_dict(prepared)) != asdict(config):
            raise ValueError('matching ready prepare with real engine probe required before train')
        if (root / 'pointers.json').exists() or ((root / 'rl_config.json').exists() and not bootstrap_retry):
            raise FileExistsError('run exists; explicitly use --resume')
    else:
        if asdict(RLConfig.from_dict(json.loads((root / 'rl_config.json').read_text()))) != asdict(config):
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
            # Each committed row ends in a newline. A signal may interrupt the last append.
            lines = log.read_bytes().split(b'\n')[:-1]
            rows = (json.loads(line) for line in lines)
            temporary = log.with_suffix('.tmp')
            temporary.write_text(''.join(json.dumps(r) + '\n' for r in rows
                                 if r.get('rollout_id', 0) <= state['rollout_id']))
            temporary.replace(log)
        for folder in ('milestones', 'evaluation'):
            for directory in (root / folder).glob('*_*'):
                number = directory.name.rsplit('_', 1)[-1]
                if number.isdigit() and int(number) > state['completed_rounds']:
                    shutil.rmtree(directory)
        _cleanup(root, state, config)
    else:
        write_json(root / 'rl_config.json', asdict(config))
    aux = None
    if config.sft_aux.enabled and config.sft_aux.weight:
        cache = root / 'sft_aux_files.txt'
        prepared_cache = json.loads((root / 'prepare.json').read_text()).get('sft_aux_manifest')
        manifest = root / prepared_cache if prepared_cache else None
        if manifest is None and (resume or bootstrap_retry) and cache.is_file():
            manifest = cache
        aux = AuxiliaryStream(config.sft_aux, vocab, config.seed,
                              state.get('sft_cursor'), state.get('sft_steps', 0), manifest=manifest)
        if aux.files is not None and manifest is None:
            aux.save_manifest(cache)
    ppo = copy.copy(config.ppo)
    ppo.reference_weight = state.get('reference_weight', ppo.reference_weight)
    session_start = time.monotonic()
    previous_elapsed = state['elapsed_seconds']
    if (root / 'interrupted.json').exists():
        interruption = json.loads((root / 'interrupted.json').read_text())
        previous_elapsed = max(previous_elapsed, interruption.get('elapsed_seconds', 0.))
    deadline = None if config.wall_seconds is None else session_start + max(0., config.wall_seconds - previous_elapsed)
    seeds = list(range(config.development_seed_start,
                       config.development_seed_start + config.development_seed_count))
    def evaluation(label, eval_seeds=seeds, completed_rows=()):
        directory = root / 'evaluation' / label
        if directory.exists():
            shutil.rmtree(directory)  # uncommitted retry only, under this run
        if not fast:
            reference.to(config.device)
        return evaluate_checkpoint(model.policy if fast else model, vocab, reference, seeds=eval_seeds, output_dir=directory,
                    parallel_envs=config.collection.parallel_envs,
                    inference_batch=config.collection.inference_batch, deadline=deadline,
                    replay_limit=config.collection.keep_replays, collection=config.collection, precision=model.precision,
                    completed_rows=completed_rows)

    rank_rewards = _rank_rewards(config)
    selection_metric = config.evaluation.selection_metric
    fast_seeds = seeds[:config.evaluation.fast_seed_count]
    fast_seed_set = set(fast_seeds)

    def record_fast_evaluation(row, label, fast_rows):
        old = root / 'evaluation' / state['fast_best_label'] / 'results.json'
        previous = [r for r in json.loads(old.read_text()) if r['seed'] in fast_seed_set]
        if selection_metric == 'combined':
            comparison = paired_bootstrap(fast_rows, previous)
        else:
            comparison = paired_bootstrap([r for r in fast_rows if r['opponent'] == 'sft'],
                                          [r for r in previous if r['opponent'] == 'sft'])
        row['fast_evaluation'] = dict(summarize_evaluation(fast_rows), paired_vs_fast_best=comparison)
        if comparison['confirmed_improvement']:
            state['fast_best_label'] = label
        return comparison['confirmed_improvement']

    if not resume:
        try:
            baseline_rows, baseline = evaluation('baseline')
        except (TimeoutError, KeyboardInterrupt) as error:
            write_json(root / 'interrupted.json', dict(reason=str(error), resume_from=None,
                       stage='baseline', partial_round_committed=False,
                       elapsed_seconds=previous_elapsed + time.monotonic() - session_start))
            return None
        state['fast_best_label'] = 'baseline'
        state['best_key'], _ = _selection(baseline, selection_metric, rank_rewards, 0)
        _append(root, dict(round=0, evaluation=baseline, stage='baseline'))
        state['elapsed_seconds'] = time.monotonic() - session_start
        save_checkpoint(root, model, vocab, optimizer, state, asdict(config), generator, best=True)
    baseline_rows = json.loads((root / 'evaluation' / 'baseline' / 'results.json').read_text())
    baseline_summary = json.loads((root / 'evaluation' / 'baseline' / 'evaluation.json').read_text())
    _, baseline_rank = _selection(baseline_summary, selection_metric, rank_rewards, 0)
    try:
        while config.rounds is None or state['completed_rounds'] < config.rounds:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('trial budget exhausted')
            rollout_path = root / 'rollouts' / f"rollout_{state['rollout_id']:04d}"
            rollout_path.parent.mkdir(parents=True, exist_ok=True)
            if rollout_path.exists():
                shutil.rmtree(rollout_path)
            collection_config = copy.copy(config.collection)
            if fast:
                history = state['history']
                if not state['warmup_complete']:
                    collection_config.min_games = max(collection_config.min_games, config.critic.warmup_min_games)
            else:
                history = [(load_actor(Path(p), device=config.device)[0], Path(p).name) for p in state['history']]
                reference.to(config.device)
            episodes, collection = _collect(config, model, vocab, reference, history,
                         collection=collection_config, output_dir=rollout_path,
                         rollout_id=state['rollout_id'], policy_version=state['policy_version'], grp=grp,
                         history_ranks=state.get('history_ranks'), deadline=deadline)
            if fast:
                ranks = state.setdefault('history_ranks', {})
                for path in history:
                    metrics = collection['opponents'].get(path)
                    if metrics:
                        rank = metrics['average_rank']
                        ranks[path] = .5 * (ranks.get(path, rank) + rank)
            del history
            records = compute_returns(episodes, config.gamma, config.gae_lambda)
            reference.to('cpu')
            if not state['warmup_complete']:
                warmup = copy.deepcopy(config.ppo)
                warmup.epochs = config.critic.warmup_epochs if fast else config.warmup_epochs
                warm_optimizer = torch.optim.AdamW(model.value_head.parameters(), lr=config.critic.warmup_lr if fast else config.warmup_lr)
                update = ppo_update(model, warm_optimizer, records, collator, warmup, generator,
                                    value_only=True, deadline=deadline,
                                    eval_batch_size=config.collection.offline_batch if fast else None)
                state['warmup_complete'] = True
                stage = 'value_warmup'
            else:
                update = ppo_update(model, optimizer, records, collator, ppo, generator, deadline=deadline, aux=aux,
                                    eval_batch_size=config.collection.offline_batch if fast else None)
                if aux is not None:
                    state.update(sft_cursor=aux.cursor, sft_steps=aux.steps)
                if ppo.adaptive_ref_kl:
                    if update['ref_kl'] > ppo.ref_kl_high:
                        ppo.reference_weight = min(.1, ppo.reference_weight * 1.25)
                    elif update['ref_kl'] < ppo.ref_kl_low:
                        ppo.reference_weight = max(.005, ppo.reference_weight / 1.25)
                    state['reference_weight'] = ppo.reference_weight
                stage = 'ppo'
                state['completed_rounds'] += 1
                state['policy_version'] += 1
            state['rollout_id'] += 1
            state['total_games'] += collection['games']
            state['total_decisions'] += collection['decisions']
            state['optimizer_steps'] += update['optimizer_steps']
            row = dict(round=state['completed_rounds'], rollout_id=state['rollout_id'], stage=stage, collection=collection, update=update)
            best = False
            number = state['completed_rounds']
            schedule = config.evaluation
            full = stage == 'ppo' and (not fast or number % schedule.full_every_rounds == 0)
            fast_rows = []
            if fast and stage == 'ppo' and not full and number % schedule.fast_every_rounds == 0:
                label = f'fast_{number:04d}'
                fast_rows, _ = evaluation(label, fast_seeds)
                full = record_fast_evaluation(row, label, fast_rows)
            if full:
                label = f'round_{number:04d}'
                rows, metrics = evaluation(label, completed_rows=fast_rows)
                if fast and not fast_rows:
                    record_fast_evaluation(row, label, [r for r in rows if r['seed'] in fast_seed_set])
                metrics['paired_vs_sft'] = paired_bootstrap(rows, baseline_rows)
                metrics['paired_opponents'] = {
                    kind: paired_bootstrap([r for r in rows if r['opponent'] == kind],
                                           [r for r in baseline_rows if r['opponent'] == kind])
                    for kind in ('heuristic', 'sft')
                }
                row['evaluation'] = metrics
                key, eval_rank = _selection(metrics, selection_metric, rank_rewards, number)
                best = key < state['best_key']
                if best:
                    state['best_key'] = key
                state['last_full_rank'] = eval_rank
                state['regressions'] = state['regressions'] + 1 if eval_rank >= baseline_rank + .1 else 0
            milestone = fast and stage == 'ppo' and number % schedule.milestone_every_rounds == 0
            archive = best or (milestone and state.get('last_full_rank', baseline_rank) <= baseline_rank)
            if archive:
                _archive_history(root, model, vocab, number, state, config.opponents.history_pool_size if fast else 2)
            if milestone:
                directory = root / 'milestones' / f'actor_{number:04d}'
                directory.mkdir(parents=True, exist_ok=True)
                torch.save(model.policy.state_dict(), directory / 'model.pt')
                write_json(directory / 'model_config.json', asdict(model.policy.config))
                vocab.save(directory / 'vocab.json')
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
            del episodes, records
            from .report import render_training
            render_training(root)
            if full and state['regressions'] >= (3 if fast else 2):
                write_json(root / 'regression.json', dict(round=number, baseline_rank=baseline_rank,
                           consecutive_full_evaluations=state['regressions'], evaluation=row['evaluation']))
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
