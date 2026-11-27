from dataclasses import dataclass, field
from pathlib import Path
import torch
from torch.nn import functional as F

from mjgpt_converter.io import iter_mjson_files
from mjgpt_training.dataset import MjsonStreamingPolicyDataset, JsonlPolicyDataset
from .data_sources import excluded_games
from .model import autocast, model_inputs


@dataclass
class AuxConfig:
    enabled: bool = False
    inputs: list[str] = field(default_factory=list)
    exclude_manifest: str = 'out/val_manifest_70files.txt'
    weight: float = .03
    batch_size: int = 8
    every_optimizer_steps: int = 2
    shuffle_buffer_size: int = 2048


def _manifest_files(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if entry := line.strip():
                yield path.parent / entry


class AuxiliaryStream:
    def __init__(self, config, vocab, seed, cursor=None, step=0, *, manifest=None):
        self.config = config
        self.steps = step
        self.cursor = cursor
        self.excluded = excluded_games(config.exclude_manifest)
        paths = [Path(p) for p in config.inputs]
        options = dict(vocab=vocab, resume_cursors={0: cursor} if cursor else {}, repeat=True)
        self.slices = bool(paths) and all(p.name.endswith(('.jsonl', '.jsonl.gz')) for p in paths)
        self.files = None
        if self.slices:
            dataset = JsonlPolicyDataset(paths, **options)
        else:
            if manifest is not None:
                # Keep the exact file order used to create the checkpoint's stream cursor.
                files = [p for p in _manifest_files(manifest) if p.name not in self.excluded]
            else:
                files = set()
                for path in paths:
                    entries = _manifest_files(path) if path.suffix == '.txt' else iter_mjson_files(path)
                    files.update(p for p in entries if p.name not in self.excluded)
                files = sorted(files)
            if not files:
                raise ValueError('auxiliary inputs contain no eligible mjson files')
            dataset = MjsonStreamingPolicyDataset([], files=files, seed=seed, shuffle_files=True,
                balance_years=True, shuffle_buffer_size=config.shuffle_buffer_size, strict=False, **options)
            self.files = dataset.files
        self.samples = iter(dataset)

    def save_manifest(self, path):
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            for source in self.files:
                stream.write(f'{source.absolute()}\n')
        temporary.replace(path)

    def backward(self, model, collator, device):
        self.steps += 1
        if self.steps % self.config.every_optimizer_steps:
            return None
        samples = []
        start_epoch = None
        while len(samples) < self.config.batch_size:
            sample = next(self.samples)
            self.cursor = sample.stream_cursor
            if start_epoch is None:
                start_epoch = self.cursor['epoch']
            if not samples and self.cursor['epoch'] > start_epoch + 1:
                raise ValueError('auxiliary dataset has no eligible samples')
            if self.slices:
                if sample.source is None:
                    raise ValueError('auxiliary JSONL requires source_file to exclude validation games')
                if Path(sample.source.split('#')[0]).name in self.excluded:
                    continue
            if len(sample.input_ids) <= collator.max_length:
                samples.append(sample)
        batch = collator(samples)
        with autocast(model.precision):
            logits = model.policy(**model_inputs(batch, device)).logits.float()
        labels = batch.labels.to(device)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite auxiliary loss')
        (self.config.weight * loss).backward()
        return loss.item(), (logits.argmax(-1) == labels).float().mean().item()
