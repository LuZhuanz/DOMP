from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice
import multiprocessing as mp
import json
from pathlib import Path
import random
import torch
from torch.nn import functional as F
from mjgpt_converter.io import read_events
from .data_sources import excluded_games
from .grp import GlobalRewardPredictor, PERMUTATIONS, round_feature


@dataclass
class GRPGame:
    source: str
    features: list[list[float]]
    ranks: list[int]  # zero based by fixed absolute seat


def extract_game(events, source='', *, final_scores=None, final_ranks=None):
    """Use explicit final scores or replay settlements; never labels from a partial game."""
    if not events or events[-1]['type'] != 'end_game':
        raise ValueError(f'incomplete game: {source}')
    starts = [e for e in events if e['type'] == 'start_kyoku']
    if not starts:
        raise ValueError(f'no rounds: {source}')
    # Normalize historical player ids to initial east/south/west/north, once per match.
    initial_east = (starts[0]['oya'] - starts[0]['kyoku'] + 1) % 4
    seat_order = [(initial_east + i) % 4 for i in range(4)]
    for event in starts:
        if event['oya'] != (initial_east + event['kyoku'] - 1) % 4:
            raise ValueError(f'inconsistent dealer mapping: {source}')
    if final_ranks is None:
        if final_scores is None:
            final_scores = events[-1].get('scores')
        if final_scores is None:
            scores = list(starts[0]['scores'])
            for event in events:
                kind = event['type']
                if kind == 'start_kyoku':
                    scores = list(event['scores'])
                elif kind == 'reach_accepted':
                    scores[event['actor']] -= 1000
                elif kind in ('hora', 'ryukyoku'):
                    if 'scores' in event:
                        scores = list(event['scores'])
                    elif 'deltas' in event:
                        scores = [s + d for s, d in zip(scores, event['deltas'])]
                    else:
                        raise ValueError(f'settlement without scores/deltas: {source}')
            # Reject ambiguous residual deposit allocation rather than corrupt training labels.
            if sum(scores) != 100000:
                raise ValueError(f'final score allocation requires explicit end_game scores: {source}')
            final_scores = scores
        if len(final_scores) != 4:
            raise ValueError('four player final scores required')
        order = sorted(range(4), key=lambda p: (-final_scores[p], seat_order.index(p)))
        final_ranks = [order.index(p) + 1 for p in range(4)]
    if sorted(final_ranks) != [1, 2, 3, 4]:
        raise ValueError('final ranks must be one-based permutation')
    features = [round_feature(dict(e, scores=[e['scores'][p] for p in seat_order])) for e in starts]
    return GRPGame(source, features, [final_ranks[p] - 1 for p in seat_order])


def _parse_game(path):
    try:
        return extract_game(read_events(Path(path)), path), None
    except (ValueError, KeyError) as error:
        return None, dict(source=path, reason=str(error))


def prepare_data(manifest: Path, output: Path, *, exclude: Path | None = None,
                 validation_fraction=.1, seed=43, sample_games=50000, workers=1):
    excluded = excluded_games(exclude)
    if manifest.is_dir():
        paths = manifest.absolute().rglob('*.mjson')
    else:
        paths = {Path(s.strip()).resolve() for s in manifest.read_text().splitlines() if s.strip()}
    groups = defaultdict(list)
    for path in paths:
        if path.name not in excluded:
            year = next((s for s in reversed(path.parts[:-1]) if len(s) == 4 and s.isdigit()), '')
            groups[year].append(str(path))
    rng = random.Random(seed)
    for group in groups.values():
        group.sort()
        rng.shuffle(group)
    def balanced_paths():
        while groups:
            years = sorted(groups)
            rng.shuffle(years)
            for year in years:
                yield groups[year].pop()
                if not groups[year]:
                    del groups[year]

    target = min(sample_games, sum(map(len, groups.values())))
    if target < 2 or workers < 1 or not 0 < validation_fraction < 1:
        raise ValueError('need two games, positive workers and a validation fraction between zero and one')
    val_count = min(target - 1, max(1, round(target * validation_fraction)))
    validation = set(rng.sample(range(target), val_count))
    output.mkdir(parents=True)
    report = dict(seed=seed, excluded=len(excluded), training_games=0, validation_games=0, rejected=[])
    with ExitStack() as stack:
        pool = stack.enter_context(mp.get_context('spawn').Pool(workers)) if workers > 1 else None
        logs = {split: (stack.enter_context((output / f'{split}.jsonl').open('w')),
                        stack.enter_context((output / f'{split}_files.txt').open('w')))
                for split in ('training', 'validation')}
        selected = balanced_paths()
        accepted = 0
        while accepted < target:
            batch = list(islice(selected, min(2048, target - accepted)))
            if not batch:
                break
            games = pool.imap(_parse_game, batch, chunksize=16) if pool else map(_parse_game, batch)
            for game, rejected in games:
                if rejected:
                    report['rejected'].append(rejected)
                    continue
                split = 'validation' if accepted in validation else 'training'
                stream, manifest_out = logs[split]
                stream.write(json.dumps(game.__dict__) + '\n')
                manifest_out.write(game.source + '\n')
                report[f'{split}_games'] += 1
                accepted += 1
    (output / 'prepare.json').write_text(json.dumps(report, indent=2))
    if not report['training_games'] or not report['validation_games']:
        raise ValueError('no usable games in a split; inspect prepare.json')
    return report


def iter_prefixes(path, generator, shuffle=True, chunk_size=256):
    """Bounded memory; file-level split is fixed before expanding prefixes."""
    chunk = []
    with Path(path).open() as stream:
        for line in stream:
            game = json.loads(line)
            features = torch.tensor(game['features'], dtype=torch.float32)
            ranks = torch.tensor(game['ranks'], dtype=torch.long)
            chunk.extend((features[:i + 1], ranks) for i in range(len(features)))
            if len(chunk) >= chunk_size:
                order = torch.randperm(len(chunk), generator=generator).tolist() if shuffle else range(len(chunk))
                yield from (chunk[i] for i in order)
                chunk = []
    order = torch.randperm(len(chunk), generator=generator).tolist() if shuffle else range(len(chunk))
    yield from (chunk[i] for i in order)


@torch.inference_mode()
def validate_grp(model, path, batch_size=128):
    stats = dict(samples=0, nll=0., accuracy=0., brier=0., expected_rank_mae=0.)
    batch = []
    device = next(model.parameters()).device
    def consume(items):
        prefixes = [p.to(device) for p, _ in items]
        ranks = torch.stack([r for _, r in items]).to(device)
        logits = model(prefixes)
        labels = model.labels(ranks)
        matrix = model.rank_probabilities(logits)
        expected = matrix @ torch.arange(4, dtype=torch.float32, device=device)
        stats['samples'] += len(items)
        stats['nll'] += F.cross_entropy(logits, labels, reduction='sum').item()
        stats['accuracy'] += (logits.argmax(-1) == labels).sum().item()
        stats['brier'] += (matrix - F.one_hot(ranks, 4)).square().sum().item() / 4
        stats['expected_rank_mae'] += (expected - ranks).abs().sum().item() / 4
    model.eval()
    for sample in iter_prefixes(path, None, shuffle=False):
        batch.append(sample)
        if len(batch) == batch_size:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    if not stats['samples']:
        raise ValueError('empty GRP validation data')
    for name in ('nll', 'accuracy', 'brier', 'expected_rank_mae'):
        stats[name] /= stats['samples']
    return stats


def train_grp(data_dir, output, *, epochs=5, batch_size=128, lr=1e-3, seed=43, device='cpu'):
    """Explicit training command; never called by prepare or the PPO driver."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    torch.manual_seed(seed)
    model = GlobalRewardPredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    best = float('inf')
    for epoch in range(epochs):
        model.train()
        batch, count, loss_sum = [], 0, 0.
        def update(items):
            prefixes = [p.to(device) for p, _ in items]
            ranks = torch.stack([r for _, r in items]).to(device)
            loss = F.cross_entropy(model(prefixes), model.labels(ranks))
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite GRP loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            return loss.item() * len(items)
        for sample in iter_prefixes(data_dir / 'training.jsonl', generator):
            batch.append(sample)
            if len(batch) == batch_size:
                loss_sum += update(batch)
                count += len(batch)
                batch = []
        if batch:
            loss_sum += update(batch)
            count += len(batch)
        if not count:
            raise ValueError('empty GRP training data')
        validation = validate_grp(model, data_dir / 'validation.jsonl', batch_size)
        row = dict(epoch=epoch + 1, train_loss=loss_sum / count, validation=validation)
        with (output / 'train.log.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')
        state = dict(config=model.config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     epoch=epoch + 1, permutations=[list(p) for p in PERMUTATIONS], validation=validation,
                     data_dir=str(data_dir.resolve()), seed=seed)
        for name in ['latest.pt'] + (['best.pt'] if validation['nll'] < best else []):
            temp = output / (name + '.tmp')
            torch.save(state, temp)
            temp.replace(output / name)
        best = min(best, validation['nll'])
    return output / 'best.pt'
