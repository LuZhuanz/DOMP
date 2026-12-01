"""CPU game workers exchange visible token batches with a single policy inference process."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from mjgpt_inference.prediction import Prediction
from mjgpt_training.collator import PolicyCollator
from .checkpoint import load_policy, write_json
from .grp import RANK_REWARDS
from .model import autocast, critic_inputs, model_inputs
from .trajectory import Decision, Episode, assign_round_rewards


@dataclass
class OpponentConfig:
    selfplay_4seat_ratio: float = .6
    sft_ratio: float = .2
    history_ratio: float = .2
    non_selfplay_learner_seats: int = 2
    history_pool_size: int = 10
    pfsp_power: float = 2.


@dataclass(frozen=True)
class Game:
    game_id: str
    seed: int
    learners: tuple
    opponent: str
    training: bool
    replay_dir: Path | None = None
    sampling_seed: int = 43


@dataclass
class Seat:
    name: str


class Recorder:
    def __init__(self, game, privileged):
        self.seats = game.learners if game.training else ()
        self.privileged = privileged
        self.decisions = defaultdict(list)

    def record(self, env, view, prediction, decision_id):
        if view.seat not in self.seats:
            return
        sample, logp = prediction.training_data
        prediction.training_data = None
        oracle = None
        if self.privileged:
            from .oracle import extract_oracle
            oracle = extract_oracle(env, view.seat, view.state.wall_left).astype(np.float16)
        self.decisions[view.seat].append(Decision(
            sample.input_ids, sample.choice_position, sample.action_positions, prediction.index,
            logp, [], 0., view.event_index, decision_id, [], sample.decision_type, z_oracle=oracle))


def play_training_game(game, vocab, max_length, privileged):
    from mjgpt_inference.policy import BaselineAgent
    from mjgpt_inference.runner import play_game_steps
    agents = [Seat('learner') if p in game.learners else
              (BaselineAgent('heuristic') if game.opponent == 'heuristic' else Seat(game.opponent))
              for p in range(4)]
    recorder = Recorder(game, privileged) if game.training else None
    token_dtype = np.int16 if len(vocab.id_to_token) <= 32768 else np.int32
    position_dtype = np.int16 if max_length <= 32768 else np.int32
    rngs = [np.random.default_rng([game.sampling_seed, game.seed, game.learners[0], p]) for p in range(4)]
    driver = play_game_steps(agents, seed=game.seed, mode='hanchan', game_id=game.game_id,
                             output_dir=game.replay_dir, challenger_seat=game.learners[0], recorder=recorder)
    try:
        request = next(driver)
        while True:
            agent, view, obs, candidates, kind = request
            if isinstance(agent, BaselineAgent):
                prediction = agent.predict(view, obs, candidates, kind)
            else:
                sample, trimmed = view.encoded_sample(kind, candidates, vocab, max_length)
                sample = replace(sample, input_ids=np.asarray(sample.input_ids, dtype=token_dtype),
                                 action_positions=np.asarray(sample.action_positions, dtype=position_dtype))
                logp = yield agent.name, sample
                sampling = game.training and view.seat in game.learners
                if sampling:
                    probs = np.exp(logp.astype(np.float64))
                    action = int(rngs[view.seat].choice(len(logp), p=probs/probs.sum()))
                else:
                    action = int(logp.argmax())
                prediction = Prediction(action, [], trimmed_river_entries=trimmed)
                if game.replay_dir:
                    prediction.probabilities = np.exp(logp).tolist()
                    prediction.input_text = view.sample(kind, candidates, vocab, max_length)[0].input_text
                if sampling:
                    prediction.training_data = (sample, logp)
            request = driver.send(prediction)
    except StopIteration as done:
        result = done.value
        if result['status'] != 'complete':
            raise RuntimeError(f"{game.game_id}: {result['traceback']}")
        result['opponent'] = game.opponent
        starts = result.pop('starts', [])
        episodes = [Episode(game.game_id, game.seed, seat, 0, game.opponent, rows,
                            result['ranks'][seat], result['scores'][seat])
                    for seat, rows in sorted(recorder.decisions.items())] if recorder else []
        return result, episodes, starts
    finally:
        driver.close()


def _worker(connection, vocab, max_length, privileged):
    try:
        while (jobs := connection.recv()) is not None:
            active = [play_training_game(job, vocab, max_length, privileged) for job in jobs]
            replies = [None] * len(active)
            while active:
                pending, queries, completed = [], [], []
                for game, reply in zip(active, replies):
                    try:
                        queries.append(game.send(reply))
                        pending.append(game)
                    except StopIteration as done:
                        completed.append(done.value)
                connection.send(('batch', queries, completed))
                active = pending
                if pending:
                    replies = connection.recv()
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        connection.send(('error', traceback.format_exc(), []))
    finally:
        connection.close()


class InferencePool:
    def __init__(self, vocab, max_length, config, device, precision, privileged=False):
        ctx = mp.get_context('spawn')
        self.workers = []
        self.config, self.device, self.precision = config, torch.device(device), precision
        self.collator = PolicyCollator(pad_id=vocab.pad_id, max_length=max_length)
        try:
            for _ in range(config.env_workers):
                parent, child = ctx.Pipe()
                worker = ctx.Process(target=_worker, args=(child, vocab, max_length, privileged), daemon=True)
                worker.start()
                child.close()
                self.workers.append((worker, parent))
        except BaseException:
            self.close()
            raise

    def close(self):
        for worker, connection in self.workers:
            connection.close()
            if worker.is_alive():
                worker.terminate()
            worker.join()

    @torch.inference_mode()
    def run(self, jobs, policies, deadline):
        active = set()
        for index, (_, conn) in enumerate(self.workers):
            group = jobs[index::len(self.workers)]
            if group:
                conn.send(group)
                active.add(conn)
        results = []
        while active:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('game collection deadline reached')
            ready = wait(active, timeout=.5)
            if not ready:
                continue
            groups, responses = defaultdict(list), {}
            until = time.monotonic() + .003
            while ready:
                for conn in ready:
                    status, queries, done = conn.recv()
                    if status == 'error':
                        raise RuntimeError(queries)
                    results.extend(done)
                    if not queries:
                        active.remove(conn)
                        continue
                    responses[conn] = [None] * len(queries)
                    for index, (tag, sample) in enumerate(queries):
                        groups[tag].append((conn, index, sample))
                remaining = active - responses.keys()
                if not remaining or sum(map(len, groups.values())) >= self.config.inference_batch:
                    break
                ready = wait(remaining, timeout=max(0., until - time.monotonic()))
            for tag, group in groups.items():
                policy = policies[tag]
                if next(policy.parameters()).device != self.device:
                    policy.to(self.device)
                for offset in range(0, len(group), self.config.inference_batch):
                    part = group[offset:offset + self.config.inference_batch]
                    batch = self.collator([sample for _, _, sample in part])
                    with autocast(self.precision):
                        logits = policy(**model_inputs(batch, self.device)).logits
                    values = logits.float().log_softmax(-1).cpu().numpy()
                    for row, (conn, index, sample) in zip(values, part):
                        probs = row[:len(sample.action_positions)].copy()
                        if not np.isfinite(probs).all():
                            raise FloatingPointError(f'nonfinite rollout distribution for {tag}')
                        responses[conn][index] = probs
            for conn, replies in responses.items():
                conn.send(replies)
        return sorted(results, key=lambda item: item[0]['game_id'])


@torch.inference_mode()
def offline_values(model, reference, records, collator, batch_size, tolerance):
    device = next(model.parameters()).device
    ordered = sorted(records, key=lambda r: len(r.input_ids))
    largest_error = 0.
    for policy_pass in (False, True):
        if policy_pass:
            reference.to(device)
        for offset in range(0, len(ordered), batch_size):
            part = ordered[offset:offset + batch_size]
            batch = collator([r.sample() for r in part])
            inputs = model_inputs(batch, device)
            if policy_pass:
                with autocast(model.precision):
                    logits = reference(**inputs).logits
            else:
                output = model(**inputs, **critic_inputs(model, part, device))
                if not output.values.isfinite().all():
                    raise FloatingPointError('nonfinite old value')
                for record, value in zip(part, output.values.tolist()):
                    record.old_value = value
                logits = output.logits
            rows = logits.float().log_softmax(-1).cpu().numpy()
            for record, row in zip(part, rows):
                row = row[:len(record.action_positions)]
                if not np.isfinite(row).all():
                    raise FloatingPointError('nonfinite offline distribution')
                if policy_pass:
                    record.reference_log_probs = row.copy()
                else:
                    error = float(np.max(np.abs(row - record.old_log_probs)))
                    if error > tolerance:
                        failure = ValueError(f'behavior log-prob mismatch at decision {record.decision_id}: {error} > {tolerance}')
                        failure.add_note(f'input_ids={record.input_ids.tolist()}, old={record.old_log_probs.tolist()}, '
                                         f'recomputed={row.tolist()}, action={record.action}')
                        raise failure
                    largest_error = max(largest_error, error)
    reference.cpu()
    return largest_error


def collect_fast(model, vocab, reference, history, *, config, opponents, output_dir, rollout_id,
                 policy_version, grp=None, deadline=None, seed=43, history_ranks=None, tolerance=1e-5,
                 rank_rewards=RANK_REWARDS):
    from .evaluate import summarize_results
    from .report import render_rollout
    output_dir.mkdir(parents=True)
    rng = random.Random(f'{seed}:{rollout_id}')
    device = next(model.parameters()).device
    batch_games = config.env_workers * config.envs_per_worker
    pool = InferencePool(vocab, model.policy.config.max_position_embeddings, config, device,
                         model.precision, model.critic_config.mode == 'detached_privileged')
    policies = dict(learner=model.policy, sft=reference.cpu())
    results, episodes, metrics = [], [], defaultdict(list)
    replay_ids = set(rng.sample(range(config.min_games), min(config.keep_replays, config.min_games)))
    started = time.monotonic()
    # Each group reserves four seeds. A wall has four distinct 1v3 or two distinct 2v2 lineups.
    kinds = ('selfplay_4seat', 'vs_sft', 'vs_history')
    weights = (opponents.selfplay_4seat_ratio, opponents.sft_ratio, opponents.history_ratio)
    schedule = []
    assigned = [0, 0, 0]
    for i in range((config.max_games + 3) // 4):
        k = max(range(3), key=lambda j: weights[j] * (i+1) - assigned[j])
        assigned[k] += 1
        schedule.append(kinds[k])
    # Shuffle short blocks so a small rollout still sees all three table types.
    for i in range(0, len(schedule), 5):
        block = schedule[i:i+5]
        rng.shuffle(block)
        schedule[i:i+5] = block
    history_choices = {}
    scores = [max(.1, (history_ranks or {}).get(p, 2.5) - 1.5)**opponents.pfsp_power for p in history]
    decisions = 0
    try:
        while len(results) < config.min_games or decisions < config.min_decisions:
            start = len(results)
            if start >= config.max_games:
                raise RuntimeError('rollout target not reached within game cap')
            jobs = []
            # Share one PFSP draw across new groups in this wave. A split group keeps its earlier draw.
            wave_opponent = None
            for i in range(start, min(start + batch_games, config.max_games)):
                group, rotation = divmod(i, 4)
                kind = schedule[group]
                game_seed = 4000000 + rollout_id * config.max_games + group * 4
                if kind == 'selfplay_4seat':
                    seats, opponent = (0, 1, 2, 3), 'selfplay'
                    game_seed += rotation
                else:
                    seats = (rotation,)
                    if opponents.non_selfplay_learner_seats == 2:
                        seats = (rotation, (rotation + 2) % 4)
                        game_seed += rotation // 2
                    opponent = 'sft'
                    if kind == 'vs_history' and history:
                        if group not in history_choices:
                            if wave_opponent is None:
                                wave_opponent = rng.choices(history, weights=scores)[0]
                            history_choices[group] = wave_opponent
                        opponent = history_choices[group]
                        if opponent not in policies:
                            policies[opponent] = load_policy(opponent)[0]
                jobs.append(Game(f'g{i:06d}-seed-{game_seed}', game_seed, seats, opponent, True,
                                 output_dir if i in replay_ids else None, seed))
            for row, played, starts in pool.run(jobs, policies, deadline):
                results.append(row)
                for episode in played:
                    episode.policy_version = policy_version
                    assign_round_rewards(episode, starts, grp, rank_rewards=rank_rewards)
                    episodes.append(episode)
                    decisions += len(episode.decisions)
                    metrics[episode.opponent].append(dict(row, challenger_seat=episode.seat))
                if (output_dir / 'games' / row['game_id']).exists():
                    write_json(output_dir / 'games' / row['game_id'] / 'rl_rewards.json',
                               {ep.seat: ep.reward_details for ep in played})
            for tag in list(policies):
                if tag not in ('learner', 'sft'):
                    del policies[tag]
            reference.cpu()
    finally:
        pool.close()
    sampled = time.monotonic() - started
    records = [r for e in episodes for r in e.decisions]
    error = offline_values(model, reference, records, pool.collator, config.offline_batch, tolerance)
    stats = dict(games=len(results), decisions=decisions, seconds=time.monotonic()-started,
                 sampling_seconds=sampled, learner_decisions_per_second=decisions/sampled,
                 games_per_hour=3600*len(results)/sampled, behavior_log_prob_error=error,
                 opponents={op: summarize_results(rows) for op, rows in metrics.items()})
    against_history = [row for op, rows in metrics.items() if op in history for row in rows]
    stats['table_metrics'] = {kind: summarize_results(rows) for kind, rows in
        [('selfplay_4seat', metrics['selfplay']), ('vs_sft', metrics['sft']), ('vs_history', against_history)] if rows}
    write_json(output_dir / 'collection.json', stats)
    write_json(output_dir / 'results.json', results)
    render_rollout(output_dir, [e for e in episodes if (output_dir/'games'/e.game_id).exists()])
    return episodes, stats
