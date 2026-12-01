from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time
import torch

from mjgpt_training.collator import PolicyCollator
from mjgpt_training.tokenizer import encode_sample
from .grp import RANK_REWARDS
from .model import autocast, model_inputs
from .trajectory import Decision, Episode, assign_rewards


class RolloutAgent:
    def __init__(self, model, vocab, reference, *, seed, version, sampling=True, name='learner', precision='fp32'):
        self.model, self.vocab, self.reference = model, vocab, reference
        self.version, self.sampling, self.name = version, sampling, name
        self.policy = getattr(model, 'policy', model)
        self.precision = precision
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.collator = PolicyCollator(pad_id=vocab.pad_id,
                                      max_length=self.policy.config.max_position_embeddings)
        self.metadata = dict(kind='rl', version=version, sampling=sampling)

    def predict(self, view, obs, candidates, decision_type):
        return self.act_batch([(self, view, obs, candidates, decision_type)])[0]

    @staticmethod
    @torch.inference_mode()
    def act_batch(requests):
        from mjgpt_inference.prediction import Prediction
        agent = requests[0][0]
        device = next(agent.model.parameters()).device
        encoded, texts, trims = [], [], []
        started = time.perf_counter()
        for item, view, obs, candidates, kind in requests:
            sample, trimmed = view.sample(kind, candidates, item.vocab,
                                          item.policy.config.max_position_embeddings)
            encoded.append(encode_sample(sample, item.vocab))
            texts.append(sample.input_text)
            trims.append(trimmed)
        batch = agent.collator(encoded)
        inputs = model_inputs(batch, device)
        agent.model.eval()
        with autocast(agent.precision):
            output = agent.model(**inputs)
        reference = None
        if agent.reference is not None:
            agent.reference.eval()
            reference = agent.reference(**inputs).logits
        predictions = []
        for i, ((item, _, _, candidates, kind), sample) in enumerate(zip(requests, encoded)):
            logits = output.logits[i, :len(candidates)].float()
            logp = logits.log_softmax(-1)
            if not torch.isfinite(logp).all():
                raise FloatingPointError('invalid policy probabilities')
            probs = logp.exp().cpu()
            choice = int(torch.multinomial(probs, 1, generator=item.generator)) if item.sampling else int(logits.argmax())
            ref = reference[i, :len(candidates)].log_softmax(-1) if reference is not None else logp
            data = None
            if hasattr(output, 'values'):
                data = dict(input_ids=sample.input_ids, choice_position=sample.choice_position,
                            action_positions=sample.action_positions, action=choice,
                            old_log_probs=logp.cpu().tolist(), reference_log_probs=ref.cpu().tolist(),
                            old_value=float(output.values[i]), policy_version=item.version)
            predictions.append(Prediction(choice, probs.tolist(), logits.cpu().tolist(), texts[i], trims[i],
                                           (time.perf_counter() - started) * 1000 / len(requests), data))
        return predictions


def drive_games(games, max_batch=16, deadline=None):
    """Round-robin generators share the exact inference engine action driver."""
    active, results = [], []
    try:
        for game in games:
            try:
                active.append((game, next(game)))
            except StopIteration as done:
                results.append(done.value)
        while active:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('collection budget reached; incomplete round discarded')
            predictions = {}
            groups = defaultdict(list)
            for index, (_, request) in enumerate(active):
                agent = request[0]
                if isinstance(agent, RolloutAgent):
                    groups[(id(agent.model), id(agent.reference))].append((index, request))
                else:
                    predictions[index] = agent.predict(*request[1:])
            for group in groups.values():
                for offset in range(0, len(group), max_batch):
                    part = group[offset:offset + max_batch]
                    for (index, _), prediction in zip(part, RolloutAgent.act_batch([r for _, r in part])):
                        predictions[index] = prediction
            following = []
            for index, (game, _) in enumerate(active):
                try:
                    following.append((game, game.send(predictions[index])))
                except StopIteration as done:
                    if done.value['status'] != 'complete':
                        raise RuntimeError(f"game failed: {done.value.get('error')}")
                    results.append(done.value)
            active = following
    finally:
        for game, _ in active:
            game.close()
    return results


@dataclass
class CollectionConfig:
    min_games: int = 64
    min_decisions: int = 8192
    max_games: int = 512
    env_workers: int = 0
    envs_per_worker: int = 20
    offline_batch: int = 128
    parallel_envs: int = 8
    inference_batch: int = 16
    max_seconds: float = 1800.
    trajectory_bytes: int = 1024 ** 3
    replay_bytes: int = 256 * 1024 ** 2
    keep_replays: int = 16


def collect_rollout(model, vocab, reference, history, *, config, output_dir, rollout_id,
                    policy_version, grp=None, deadline=None, rank_rewards=RANK_REWARDS):
    from mjgpt_inference.runner import play_game_steps, read_jsonl, write_json
    import shutil
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / 'run.json', dict(mode='hanchan', rollout_id=rollout_id,
               policy_version=policy_version, action_selection='sampling', format_version=1))
    started = time.monotonic()
    deadline = min(deadline or float('inf'), started + config.max_seconds)
    episodes, results = [], []
    # Frozen current opponent shares the fixed actor during collection; no optimizer runs here.
    group = 0
    replay_total = 0
    order_rng = torch.Generator().manual_seed(4000000 + rollout_id)
    schedule = []
    for _ in range(32):
        schedule.extend([['sft', 'sft', 'history', 'current'][i]
                         for i in torch.randperm(4, generator=order_rng).tolist()])
    max_groups = min(128, config.max_games // 4)
    while len(episodes) < config.min_games or sum(len(e.decisions) for e in episodes) < config.min_decisions:
        if group >= max_groups:
            raise RuntimeError('rollout target not reached within game cap')
        jobs = []
        # Complete whole four-seat groups, with at most parallel_envs live generators.
        group_count = min(max(1, config.parallel_envs // 4), max_groups - group)
        for group_index in range(group, group + group_count):
            seed = 4000000 + rollout_id * 10000 + group_index
            kind = schedule[group_index]
            if kind == 'history' and history:
                index = int(torch.randint(len(history), (1,), generator=order_rng))
                opponent_model, opponent_version = history[index]
            elif kind == 'current':
                opponent_model, opponent_version = model, f'current-{policy_version}'
            else:
                opponent_model, opponent_version = reference, 'sft'
            # The SFT reference is wrapped once to use the same batched interface.
            if not hasattr(opponent_model, 'policy'):
                from .model import MahjongActorCritic
                opponent_model = MahjongActorCritic(opponent_model).to(next(model.parameters()).device).eval()
            for seat in range(4):
                agents = [RolloutAgent(opponent_model, vocab, None, seed=seed * 32 + p,
                                      version=policy_version, sampling=False, name=str(opponent_version))
                          for p in range(4)]
                agents[seat] = RolloutAgent(model, vocab, reference, seed=seed * 32 + seat + 16,
                                          version=policy_version)
                game_id = f'seed-{seed}-seat-{seat}'
                jobs.append(play_game_steps(agents, seed=seed, mode='hanchan', game_id=game_id,
                                            output_dir=output_dir, challenger_seat=seat))
        # Respect a smaller requested concurrency while still finishing the seat group.
        batch_results = []
        for offset in range(0, len(jobs), config.parallel_envs):
            batch_results.extend(drive_games(jobs[offset:offset + config.parallel_envs],
                                            config.inference_batch, deadline))
        for result in batch_results:
            directory = output_dir / 'games' / result['game_id']
            seat = result['challenger_seat']
            events = read_jsonl(directory / 'events.mjai.jsonl')
            decisions = []
            for row in read_jsonl(directory / 'decisions.jsonl'):
                if row['actor'] != seat:
                    continue
                data = dict(row['rl'])
                if data.pop('policy_version') != policy_version:
                    raise ValueError('mixed behavior policy versions')
                decisions.append(Decision(**data, event_index=row['event_index'],
                       decision_id=row['decision_id'], candidates=[c['text'] for c in row['candidates']],
                       decision_type=row['decision_type'], applied=row['applied']))
            episode = Episode(result['game_id'], result['seed'], seat, policy_version,
                              result['agents'][(seat + 1) % 4], decisions,
                              result['ranks'][seat], result['scores'][seat])
            assign_rewards(episode, events, grp, rank_rewards=rank_rewards)
            write_json(directory / 'rl_rewards.json', episode.reward_details)
            episodes.append(episode)
            results.append(result)
            replay_size = sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
            if len(episodes) > config.keep_replays or replay_total + replay_size > config.replay_bytes:
                shutil.rmtree(directory)
            else:
                replay_total += replay_size
        group += group_count
        save = output_dir / 'rollout.pt'
        torch.save([e.to_dict() for e in episodes], save)
        if save.stat().st_size > config.trajectory_bytes:
            raise RuntimeError('trajectory storage budget exceeded')
    write_json(output_dir / 'results.json', results)
    stats = dict(games=len(episodes), decisions=sum(len(e.decisions) for e in episodes),
                 seconds=time.monotonic() - started, policy_version=policy_version, rollout_id=rollout_id)
    stats['learner_decisions_per_second'] = stats['decisions'] / stats['seconds']
    write_json(output_dir / 'collection.json', stats)
    from .report import render_rollout
    render_rollout(output_dir, episodes)
    return episodes, stats
