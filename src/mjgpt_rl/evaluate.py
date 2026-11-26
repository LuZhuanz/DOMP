from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .checkpoint import write_json


def summarize_results(results):
    ranks, scores = [], []
    counts = [0, 0, 0, 0]
    totals = dict(hands=0, wins=0, deal_ins=0, riichis=0)
    for result in results:
        if result['status'] != 'complete':
            raise ValueError('failed evaluation game')
        seat = result['challenger_seat']
        rank = result['ranks'][seat]
        ranks.append(rank)
        scores.append(result['scores'][seat] - 25000)
        counts[rank - 1] += 1
        for name, value in result.get('seat_statistics', [{}] * 4)[seat].items():
            totals[name] += value
    if not ranks:
        raise ValueError('no evaluation games')
    return dict(games=len(ranks), average_rank=float(np.mean(ranks)),
                average_net_score=float(np.mean(scores)), rank_counts=counts,
                rank_rates=[n / len(ranks) for n in counts], **totals,
                win_rate=totals['wins'] / max(1, totals['hands']),
                deal_in_rate=totals['deal_ins'] / max(1, totals['hands']),
                riichi_rate=totals['riichis'] / max(1, totals['hands']))


def paired_bootstrap(candidate, baseline, *, repetitions=2000, seed=43):
    def indexed(rows):
        data = {}
        for row in rows:
            key = row['opponent'], row['seed'], row['challenger_seat']
            if key in data or row['status'] != 'complete':
                raise ValueError('duplicate or incomplete paired evaluation')
            data[key] = row['ranks'][row['challenger_seat']]
        return data
    a, b = indexed(candidate), indexed(baseline)
    if a.keys() != b.keys():
        raise ValueError('paired evaluation keys differ')
    groups = defaultdict(dict)
    opponents = {key[0] for key in a}
    for (opponent, game_seed, seat), rank in a.items():
        groups[game_seed][opponent, seat] = rank - b[opponent, game_seed, seat]
    required = {(opponent, seat) for opponent in opponents for seat in range(4)}
    if not groups or any(set(group) != required for group in groups.values()):
        raise ValueError('each seed must have four seats for every opponent')
    values = np.array([np.mean(list(groups[s].values())) for s in sorted(groups)])
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(repetitions)])
    low, high = np.quantile(draws, [.025, .975])
    return dict(mean_rank_difference=float(values.mean()), ci95=[float(low), float(high)],
                independent_seed_clusters=len(values), repetitions=repetitions,
                confirmed_improvement=bool(high < 0))


def evaluate_checkpoint(model, vocab, reference, *, seeds, output_dir, parallel_envs=8,
                        inference_batch=16, deadline=None, replay_limit=16):
    from mjgpt_inference.runner import play_game_steps
    from mjgpt_inference.policy import BaselineAgent
    from .collector import RolloutAgent, drive_games
    from .model import MahjongActorCritic
    import shutil
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / 'run.json', dict(mode='hanchan', seeds=list(seeds),
                                          action_selection='argmax', format_version=1))
    opponent_actor = MahjongActorCritic(reference).to(next(model.parameters()).device).eval()
    results, jobs = [], []
    def finish():
        nonlocal jobs
        rows = drive_games(jobs, inference_batch, deadline)
        jobs = []
        for row in rows:
            row['opponent'] = row['agents'][(row['challenger_seat'] + 1) % 4]
        results.extend(rows)
        for row in results[replay_limit:]:
            directory = output_dir / 'games' / row['game_id']
            if directory.exists():
                shutil.rmtree(directory)
    for kind in ('heuristic', 'sft'):
        for seed in seeds:
            for seat in range(4):
                if kind == 'heuristic':
                    agents = [BaselineAgent('heuristic') for _ in range(4)]
                else:
                    agents = [RolloutAgent(opponent_actor, vocab, None, seed=0, version=0,
                                          sampling=False, name='sft') for _ in range(4)]
                agents[seat] = RolloutAgent(model, vocab, None, seed=0, version=0,
                                           sampling=False, name='candidate')
                jobs.append(play_game_steps(agents, seed=seed, mode='hanchan',
                          game_id=f'{kind}-seed-{seed}-seat-{seat}', output_dir=output_dir,
                          challenger_seat=seat))
                if len(jobs) == parallel_envs:
                    finish()
    if jobs:
        finish()
    summary = summarize_results(results)
    summary['opponents'] = {kind: summarize_results([r for r in results if r['opponent'] == kind])
                            for kind in ('heuristic', 'sft')}
    summary['average_rank'] = sum(v['average_rank'] for v in summary['opponents'].values()) / 2
    summary['average_net_score'] = sum(v['average_net_score'] for v in summary['opponents'].values()) / 2
    # Per-hand behavior statistics retain full coverage before replay pruning via result summaries.
    write_json(output_dir / 'results.json', results)
    write_json(output_dir / 'evaluation.json', summary)
    from .report import render_evaluation
    render_evaluation(output_dir, results, summary)
    return results, summary
