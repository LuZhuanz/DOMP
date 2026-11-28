from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Literal

import torch
from torch.utils.data import DataLoader

from .checkpoint import Checkpoint, find_checkpoint, restore_rng, save_checkpoint
from .collator import PolicyBatch, PolicyCollator
from .dataset import JsonlPolicyDataset, MjsonStreamingPolicyDataset, _collect_mjson_files, iter_policy_samples, order_files
from .model import MahjongPolicyModel, ModelConfig
from .tokenizer import MahjongVocab, build_vocab


DataFormat = Literal['jsonl', 'mjson']


@dataclass(frozen=True)
class TrainConfig:
    inputs: list[Path]
    data_format: DataFormat
    output_dir: Path
    vocab_path: Path | None = None
    model_size: str = 'debug'
    max_length: int = 512
    batch_size: int = 4
    max_steps: int = 20
    lr: float | None = None
    lr_schedule: str = 'constant'
    min_lr: float | None = None
    lr_warmup_steps: int = 0
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    num_workers: int = 0
    device: str = 'auto'
    precision: str = 'fp32'
    seed: int = 42
    log_every: int = 1
    limit_files: int | None = None
    limit_records: int | None = None
    strict: bool = True
    shuffle_files: bool = False
    balance_years: bool = False
    shuffle_buffer_size: int = 0
    val_inputs: list[Path] | None = None
    val_manifest: Path | None = None
    val_ratio: float = 0.0
    val_batches: int = 20
    eval_every: int = 0
    save_every: int = 0
    resume: bool = False
    resume_from: Path | None = None
    reset_data_stream: bool = False
    step_cooldown: float = 0.0
    gpu_temp_limit: int | None = None


@dataclass(frozen=True)
class TrainResult:
    steps: int
    samples: int
    final_loss: float | None
    final_accuracy_top1: float | None
    final_val_loss: float | None
    final_val_accuracy_top1: float | None
    output_dir: Path


@dataclass
class TrainingSetup:
    config: TrainConfig
    checkpoint: Checkpoint | None
    model_config: ModelConfig
    model: MahjongPolicyModel
    optimizer: torch.optim.Optimizer
    loader: DataLoader
    val_loader: DataLoader | None
    stream: dict
    steps: int
    samples: int
    precision: str
    lr_schedule: dict


def _sampler_settings(config: TrainConfig) -> dict:
    return {key: getattr(config, key) for key in (
        'data_format', 'seed', 'batch_size', 'num_workers', 'shuffle_files', 'balance_years',
        'shuffle_buffer_size', 'limit_files', 'limit_records', 'strict',
    )}


def _setup(config: TrainConfig) -> TrainingSetup:
    if config.max_steps < 1 or config.batch_size < 1 or config.log_every < 1:
        raise ValueError('max_steps, batch_size and log_every must be positive')
    if config.num_workers < 0 or config.shuffle_buffer_size < 0:
        raise ValueError('workers and shuffle buffer size must be nonnegative')
    if not 0 <= config.val_ratio < 1 or config.val_batches < 1:
        raise ValueError('invalid validation ratio or batch count')
    if min(config.eval_every, config.save_every) < 0:
        raise ValueError('eval_every and save_every must be nonnegative')
    if not 0 <= config.step_cooldown < float('inf'):
        raise ValueError('step_cooldown must be finite and nonnegative')
    if config.lr_schedule not in ('constant', 'cosine'):
        raise ValueError(f'unknown lr_schedule: {config.lr_schedule}')
    if config.lr_warmup_steps < 0:
        raise ValueError('lr_warmup_steps must be nonnegative')
    if config.min_lr is not None and config.min_lr < 0:
        raise ValueError('min_lr must be nonnegative')
    if config.balance_years and not config.shuffle_files:
        raise ValueError('balance_years requires shuffle_files')
    if config.data_format != 'mjson' and (config.balance_years or config.shuffle_buffer_size):
        raise ValueError('year balancing and sample shuffling currently require mjson inputs')
    if config.resume and config.resume_from:
        raise ValueError('use either resume or resume_from')
    checkpoint = find_checkpoint(config.resume_from or config.output_dir) if config.resume or config.resume_from else None
    saved = checkpoint.state() if checkpoint else {}
    if checkpoint and not saved.get('data_stream') and not config.reset_data_stream:
        raise ValueError('legacy checkpoint has no data cursor/RNG; use --reset-data-stream to start a new sampling stage')
    steps, samples = int(saved.get('steps', 0)), int(saved.get('samples', 0))
    if config.max_steps <= steps:
        raise ValueError(f'max_steps is a total step target and must exceed checkpoint step {steps}')
    has_progress = (config.output_dir / 'train_state.json').exists() or (config.output_dir / 'train.log.jsonl').exists()
    has_progress = has_progress or any((config.output_dir / 'checkpoints').glob('step_*_train_state.json'))
    if has_progress and not config.resume:
        raise FileExistsError('output directory already contains training progress; use --resume or a new directory')
    if checkpoint:
        model_config = ModelConfig(**json.loads(checkpoint.path('model_config.json').read_text()))
        config = replace(config, max_length=model_config.max_position_embeddings,
                         model_size=saved['train_config']['model_size'])
        vocab = MahjongVocab.load(checkpoint.run_dir / 'vocab.json')
        if config.vocab_path and MahjongVocab.load(config.vocab_path).to_dict() != vocab.to_dict():
            raise ValueError('requested vocab differs from checkpoint vocab')
        if len(vocab.id_to_token) != model_config.vocab_size:
            raise ValueError('checkpoint model config and vocabulary differ')
    else:
        vocab = _load_or_build_vocab(config)
        model_config = ModelConfig.preset(config.model_size, vocab_size=len(vocab.id_to_token),
                                          max_position_embeddings=config.max_length)
    _set_seed(config.seed)
    device = _resolve_device(config.device)
    precision = _resolve_precision(device, config.precision)
    model = MahjongPolicyModel(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr if config.lr is not None else 3e-4,
                                  weight_decay=config.weight_decay)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint.path('model.pt'), map_location='cpu', weights_only=True))
        optimizer.load_state_dict(torch.load(checkpoint.path('optimizer.pt'), map_location='cpu', weights_only=True))
        if config.lr is not None:
            for group in optimizer.param_groups:
                group['lr'] = config.lr
    base_lr = float(config.lr if config.lr is not None else optimizer.param_groups[0]['lr'])
    lr_schedule = _init_lr_schedule(config, start_step=steps, base_lr=base_lr, saved=saved.get('lr_schedule'))
    if lr_schedule['schedule'] == 'cosine':
        next_lr = _scheduled_lr(lr_schedule, steps)
        for group in optimizer.param_groups:
            group['lr'] = next_lr
    config.output_dir.mkdir(parents=True, exist_ok=True)
    files, val_files, stream = _prepare_inputs(config, saved.get('data_stream'))
    vocab.save(config.output_dir / 'vocab.json')
    config = replace(config, lr=lr_schedule['peak_lr'],
                     min_lr=lr_schedule.get('min_lr', config.min_lr))
    dataset = _build_dataset(config, vocab, files, stream=stream, training=True)
    loader = DataLoader(dataset, batch_size=config.batch_size,
                        collate_fn=PolicyCollator(pad_id=vocab.pad_id, max_length=config.max_length),
                        num_workers=config.num_workers, generator=torch.Generator().manual_seed(config.seed))
    val_loader = None
    if val_files:
        val_loader = DataLoader(_build_dataset(config, vocab, val_files, training=False),
                                batch_size=config.batch_size,
                                collate_fn=PolicyCollator(pad_id=vocab.pad_id, max_length=config.max_length),
                                num_workers=0, generator=torch.Generator().manual_seed(config.seed + 1))
    # Iterator construction uses its own generator, so restoring dropout RNG remains exact.
    if checkpoint and not config.reset_data_stream:
        restore_rng(checkpoint)
    return TrainingSetup(config, checkpoint, model_config, model, optimizer, loader, val_loader,
                         stream, steps, samples, precision, lr_schedule)


def prepare_training(config: TrainConfig) -> dict:
    """Load the real checkpoint and inspect shuffled inputs without updating weights."""
    setup = _setup(config)
    config = setup.config
    setup.model.eval()
    device = next(setup.model.parameters()).device
    temperature_guard = _temperature_guard(device, config.gpu_temp_limit)
    preview, losses = [], []
    iterator = iter(setup.loader)
    with torch.inference_mode():
        for _ in range(2):
            batch = next(iterator, None)
            if batch is None:
                break
            if temperature_guard:
                temperature_guard()
            preview.extend(batch.sources)
            with _autocast(setup.precision):
                output = setup.model(**_model_inputs(batch, device))
            losses.append(float(output.loss.cpu()))
    del iterator
    if not losses:
        raise RuntimeError('no usable samples found during preparation')
    files = _read_file_list(Path(setup.stream['training_files']))
    years = Counter(_year(path) for path in files)
    ordered = order_files(files, shuffle_files=config.shuffle_files, balance_years=config.balance_years, seed=config.seed)
    report = {
        'training_started': False, 'optimizer_updates': 0,
        'checkpoint': str(setup.checkpoint.path('model.pt').resolve()) if setup.checkpoint else None,
        'start_step': setup.steps, 'target_step': config.max_steps, 'additional_steps': config.max_steps - setup.steps,
        'samples_at_checkpoint': setup.samples, 'model_config': asdict(setup.model_config),
        'learning_rate': setup.optimizer.param_groups[0]['lr'], 'lr_schedule': setup.lr_schedule,
        'precision': setup.precision, 'training_files': len(files),
        'validation_files': len(_read_file_list(Path(setup.stream['validation_files']))) if setup.stream['validation_files'] else 0,
        'files_by_year': dict(sorted(years.items())), 'file_order_preview': [str(p) for p in ordered[:56]],
        'batch_sources': preview, 'preview_losses': losses, 'sampler_settings': setup.stream['settings'],
        'data_stream_reset': config.reset_data_stream, 'train_config': _jsonable_train_config(config),
        'validation_policy': 'fixed file order; first val_batches batches; training shuffling is disabled for validation',
        'free_disk_bytes': shutil.disk_usage(config.output_dir).free,
        'step_cooldown': config.step_cooldown, 'gpu_temp_limit': config.gpu_temp_limit,
    }
    if setup.checkpoint:
        checkpoint_bytes = sum(setup.checkpoint.path(name).stat().st_size for name in ('model.pt', 'optimizer.pt'))
        periodic_saves = (config.max_steps // config.save_every - setup.steps // config.save_every) if config.save_every else 0
        report['estimated_output_bytes'] = checkpoint_bytes * (periodic_saves + 1)
    (config.output_dir / 'preflight.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def train(config: TrainConfig) -> TrainResult:
    setup = _setup(config)
    config = setup.config
    model, optimizer = setup.model, setup.optimizer
    device = next(model.parameters()).device
    temperature_guard = _temperature_guard(device, config.gpu_temp_limit)
    steps, samples_seen = setup.steps, setup.samples
    start_step, start_samples = steps, samples_seen
    final_loss = final_accuracy = final_val_loss = final_val_accuracy = None
    start = time.perf_counter()
    log_path = config.output_dir / 'train.log.jsonl'
    # A new stage has a separate directory/log; an in-place resume appends progress.
    with log_path.open('a' if config.resume else 'w', encoding='utf-8') as log_file:
        for batch in setup.loader:
            temperature = temperature_guard() if temperature_guard else None
            if setup.lr_schedule['schedule'] == 'cosine':
                current_lr = _scheduled_lr(setup.lr_schedule, steps)
                for group in optimizer.param_groups:
                    group['lr'] = current_lr
            inputs = _model_inputs(batch, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with _autocast(setup.precision):
                output = model(**inputs)
            output.loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            steps += 1
            samples_seen += int(batch.labels.shape[0])
            setup.stream['cursors'].update({str(k): v for k, v in batch.stream_cursors.items()})
            if batch.stream_cursors:
                last_worker = next(reversed(batch.stream_cursors))
                setup.stream['next_worker'] = (last_worker + 1) % max(1, config.num_workers)
            final_loss = float(output.loss.detach().cpu())
            final_accuracy = _accuracy_top1(output.logits.detach(), inputs['labels'])
            if config.step_cooldown:
                time.sleep(config.step_cooldown)
            should_log = steps % config.log_every == 0 or steps == start_step + 1 or steps == config.max_steps
            should_eval = setup.val_loader is not None and (
                steps == start_step + 1 or steps % (config.eval_every or config.log_every) == 0
            )
            if should_eval:
                final_val_loss, final_val_accuracy = _evaluate(
                    model, setup.val_loader, device, config.val_batches, temperature_guard, setup.precision)
            if should_log or should_eval:
                elapsed = max(time.perf_counter() - start, 1e-9)
                event = {'step': steps, 'samples': samples_seen, 'loss': final_loss,
                         'accuracy_top1': final_accuracy, 'samples_per_sec': (samples_seen - start_samples) / elapsed,
                         'session_steps': steps - start_step, 'session_samples': samples_seen - start_samples,
                         'learning_rate': optimizer.param_groups[0]['lr'], 'device': str(device),
                         'precision': setup.precision,
                         'source_years': dict(Counter(_year(Path(s.split('#', 1)[0])) for s in batch.sources if s))}
                if should_eval:
                    event.update(val_loss=final_val_loss, val_accuracy_top1=final_val_accuracy)
                if temperature is not None:
                    event['gpu_temp_before_step_c'] = temperature
                log_file.write(json.dumps(event, ensure_ascii=False, separators=(',', ':')) + '\n')
                log_file.flush()
                print(f"step={steps} samples={samples_seen} loss={final_loss:.4f} acc={final_accuracy:.3f} "
                      f"samples/s={event['samples_per_sec']:.2f}", flush=True)
            if config.save_every and steps % config.save_every == 0:
                state = _train_state(setup, steps, samples_seen)
                save_checkpoint(Checkpoint(config.output_dir / 'checkpoints', f'step_{steps}_'),
                                setup.model_config, model, optimizer, state)
            if steps >= config.max_steps:
                break
    state = _train_state(setup, steps, samples_seen)
    state.update(final_loss=final_loss, final_accuracy_top1=final_accuracy,
                 final_val_loss=final_val_loss, final_val_accuracy_top1=final_val_accuracy)
    save_checkpoint(Checkpoint(config.output_dir), setup.model_config, model, optimizer, state)
    return TrainResult(steps, samples_seen, final_loss, final_accuracy, final_val_loss, final_val_accuracy, config.output_dir)


def _train_state(setup: TrainingSetup, steps: int, samples: int) -> dict:
    return {'steps': steps, 'samples': samples, 'train_config': _jsonable_train_config(setup.config),
            'data_stream': setup.stream, 'lr_schedule': setup.lr_schedule, 'precision': setup.precision,
            'resumed_from': str(setup.checkpoint.path('model.pt').resolve()) if setup.checkpoint else None}


def _prepare_inputs(config: TrainConfig, saved_stream: dict | None):
    settings = _sampler_settings(config)
    inputs = [str(p.absolute()) for p in config.inputs]
    if saved_stream and not config.reset_data_stream:
        if settings != saved_stream['settings'] or inputs != saved_stream['inputs']:
            raise ValueError('sampling/batch/worker settings or inputs changed; use --reset-data-stream for a new stage')
        stream = {**saved_stream, 'cursors': dict(saved_stream['cursors'])}
        files = _read_file_list(Path(stream['training_files']))
        val_files = _read_file_list(Path(stream['validation_files'])) if stream['validation_files'] else None
        requested_val = _resolve_val_files(config, files) if config.val_manifest or config.val_inputs else val_files
        if requested_val is not None and {p.absolute() for p in requested_val} != {p.absolute() for p in val_files or []}:
            raise ValueError('validation split changed; use --reset-data-stream for a new stage')
    else:
        files, val_files = _resolve_train_val_inputs(config)
        stream = {'settings': settings, 'inputs': inputs, 'cursors': {}, 'next_worker': 0}
    train_manifest = config.output_dir / 'training_files.txt'
    val_manifest = config.output_dir / 'validation_files.txt'
    _write_file_list(train_manifest, files)
    if val_files:
        _write_file_list(val_manifest, val_files)
    stream.update(training_files=str(train_manifest.resolve()), validation_files=str(val_manifest.resolve()) if val_files else None)
    return files, val_files, stream


def _load_or_build_vocab(config: TrainConfig) -> MahjongVocab:
    if config.vocab_path is not None:
        return MahjongVocab.load(config.vocab_path)
    return build_vocab(iter_policy_samples(config.inputs, data_format=config.data_format,
        limit_files=config.limit_files, limit_records=config.limit_records, strict=config.strict, seed=config.seed))


def _build_dataset(config: TrainConfig, vocab: MahjongVocab, files: list[Path], *, stream=None, training: bool):
    cursors = {int(k): v for k, v in stream['cursors'].items()} if stream else {}
    common = dict(vocab=vocab, limit_records=config.limit_records if training else None,
                  resume_cursors=cursors, next_worker=stream['next_worker'] if stream else 0,
                  repeat=training and config.limit_records is None)
    if config.data_format == 'jsonl':
        return JsonlPolicyDataset(files, **common)
    return MjsonStreamingPolicyDataset([], files=files, strict=config.strict,
        shuffle_files=config.shuffle_files if training else False,
        balance_years=config.balance_years if training else False,
        shuffle_buffer_size=config.shuffle_buffer_size if training else 0, seed=config.seed, **common)


def _resolve_train_val_inputs(config: TrainConfig) -> tuple[list[Path], list[Path] | None]:
    if config.data_format == 'jsonl':
        if config.val_inputs or config.val_manifest or config.val_ratio:
            raise ValueError('validation split currently supports mjson inputs only')
        return [p.absolute() for p in config.inputs], None
    all_files = _collect_mjson_files(config.inputs, limit_files=config.limit_files)
    all_files = [p.absolute() for p in all_files]
    val_files = _resolve_val_files(config, all_files)
    if not val_files:
        return all_files, None
    val_files = [p.absolute() for p in val_files]
    val_set = set(val_files)
    missing = val_set - set(all_files)
    if missing and not config.val_inputs:
        raise ValueError(f'validation files outside training inputs: {next(iter(missing))}')
    train_files = [p for p in all_files if p not in val_set]
    if not train_files:
        raise ValueError('validation split left no training files')
    return train_files, val_files


def _resolve_val_files(config: TrainConfig, all_files: list[Path]) -> list[Path]:
    if config.val_manifest is not None:
        return _read_file_list(config.val_manifest)
    if config.val_inputs:
        return _collect_mjson_files(config.val_inputs)
    if config.val_ratio <= 0:
        return []
    if len(all_files) < 2:
        raise ValueError('val_ratio requires at least two mjson files')
    shuffled = list(all_files)
    random.Random(config.seed).shuffle(shuffled)
    count = min(len(shuffled) - 1, max(1, round(len(shuffled) * config.val_ratio)))
    return sorted(shuffled[:count])


def _read_file_list(path: Path) -> list[Path]:
    files = [Path(line.strip()) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not files:
        raise ValueError(f'file manifest is empty: {path}')
    return files


def _write_file_list(path: Path, files: list[Path]) -> None:
    with path.open('w', encoding='utf-8') as f:
        for file in files:
            f.write(str(file.absolute()) + '\n')


def _year(path: Path) -> str:
    return next((s for s in reversed(path.parts[:-1]) if len(s) == 4 and s.isdigit()), path.parent.name)


def _model_inputs(batch: PolicyBatch, device: torch.device) -> dict:
    return dict(batch.policy_inputs(device), labels=batch.labels.to(device))


def _accuracy_top1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(-1) == labels).float().mean().cpu())


def _temperature_guard(device: torch.device, limit: int | None) -> Callable[[], int] | None:
    if limit is None:
        return None
    if device.type != 'cuda' or not 5 < limit < 100:
        raise ValueError('gpu_temp_limit requires CUDA and a limit between 6 and 99 C')
    uuid = torch.cuda.get_device_properties(device).uuid
    command = ['nvidia-smi', '-i', f'GPU-{uuid}', '--query-gpu=temperature.gpu',
               '--format=csv,noheader,nounits']

    def read_temperature() -> int:
        return int(subprocess.check_output(command, text=True, timeout=5).strip())

    def wait_until_cool() -> int:
        temperature = read_temperature()
        if temperature >= limit:
            resume_at = limit - 5
            print(f'GPU temperature {temperature} C: waiting to cool to {resume_at} C', flush=True)
            while temperature > resume_at:
                time.sleep(10)
                temperature = read_temperature()
            print(f'GPU cooled to {temperature} C: resuming', flush=True)
        return temperature

    return wait_until_cool


@torch.no_grad()
def _evaluate(model, loader: DataLoader, device: torch.device, max_batches: int,
              temperature_guard: Callable[[], int] | None = None, precision: str = 'fp32') -> tuple[float, float]:
    was_training = model.training
    model.eval()
    try:
        losses, accuracies = [], []
        iterator = iter(loader)
        for _ in range(max_batches):
            batch = next(iterator, None)
            if batch is None:
                break
            if temperature_guard:
                temperature_guard()
            inputs = _model_inputs(batch, device)
            with _autocast(precision):
                output = model(**inputs)
            losses.append(float(output.loss.cpu()))
            accuracies.append(_accuracy_top1(output.logits, inputs['labels']))
        if not losses:
            raise RuntimeError('validation loader produced no batches')
        return sum(losses) / len(losses), sum(accuracies) / len(accuracies)
    finally:
        model.train(was_training)


def _resolve_device(device: str) -> torch.device:
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return torch.device(device)


def _resolve_precision(device: torch.device, requested: str) -> str:
    if requested not in ('auto', 'fp32', 'bf16'):
        raise ValueError(f'unknown precision: {requested}')
    supported = device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8
    if requested == 'bf16' and not supported:
        raise ValueError('bf16 requires an Ampere or newer CUDA device')
    bf16 = supported and requested != 'fp32'
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = bf16
    return 'bf16' if bf16 else 'fp32'


def _autocast(precision: str):
    return torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bf16' else nullcontext()


def _init_lr_schedule(config: TrainConfig, *, start_step: int, base_lr: float, saved: dict | None) -> dict:
    if config.lr_schedule == 'constant':
        return {'schedule': 'constant', 'peak_lr': base_lr}
    if (
        saved
        and saved.get('schedule') == 'cosine'
        and not config.reset_data_stream
        and (config.lr is None or config.lr == saved['peak_lr'])
        and (config.min_lr is None or config.min_lr == saved['min_lr'])
        and config.lr_warmup_steps == saved['warmup_steps']
    ):
        state = dict(saved)
        if config.max_steps > state['end_step']:
            state['end_step'] = config.max_steps
        return state
    min_lr = base_lr * 0.1 if config.min_lr is None else config.min_lr
    if not 0.0 <= min_lr <= base_lr:
        raise ValueError('min_lr must satisfy 0 <= min_lr <= lr')
    return {
        'schedule': 'cosine',
        'start_step': start_step,
        'end_step': config.max_steps,
        'peak_lr': base_lr,
        'min_lr': min_lr,
        'warmup_steps': config.lr_warmup_steps,
    }


def _scheduled_lr(lr_state: dict, step: int) -> float:
    if lr_state['schedule'] == 'constant':
        return float(lr_state['peak_lr'])
    peak_lr = float(lr_state['peak_lr'])
    min_lr = float(lr_state['min_lr'])
    warmup = int(lr_state['warmup_steps'])
    total = max(1, int(lr_state['end_step']) - int(lr_state['start_step']))
    progress = max(0, step - int(lr_state['start_step']))
    if warmup > 0 and progress < warmup:
        return peak_lr * (progress + 1) / warmup
    decay_steps = max(1, total - warmup)
    if decay_steps <= 1:
        return peak_lr
    decay_pos = min(decay_steps - 1, progress - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_pos / (decay_steps - 1)))
    return min_lr + (peak_lr - min_lr) * cosine


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonable_train_config(config: TrainConfig) -> dict:
    data = asdict(config)
    for key in ('output_dir', 'vocab_path', 'val_manifest', 'resume_from'):
        data[key] = str(data[key]) if data[key] is not None else None
    data['inputs'] = [str(p) for p in config.inputs]
    data['val_inputs'] = [str(p) for p in config.val_inputs] if config.val_inputs is not None else None
    return data
