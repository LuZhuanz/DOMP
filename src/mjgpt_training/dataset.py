from __future__ import annotations

import gzip
import json
import random
from dataclasses import replace
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from mjgpt_converter.agari import clear_agari_caches
from mjgpt_converter.converter import ConvertReport, convert_file
from mjgpt_converter.io import iter_mjson_files, read_events

from .samples import PolicySample, SampleFormatError, build_policy_sample
from .tokenizer import MahjongVocab, TokenizedSample, encode_sample


class DatasetFormatError(ValueError):
    """Raised when a training dataset input cannot be decoded."""


def iter_jsonl_records(paths: Sequence[Path]) -> Iterator[dict]:
    """Yield converter records from plain or gzip JSONL files."""
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        opener = gzip.open if path.suffix == ".gz" else Path.open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetFormatError(f"{path}:{line_number}: invalid JSON") from exc


def iter_jsonl_policy_samples(paths: Sequence[Path], *, limit_records: int | None = None) -> Iterator[PolicySample]:
    """Yield leakage-safe policy samples from converter JSONL files."""
    count = 0
    for record in iter_jsonl_records(paths):
        yield build_policy_sample(record)
        count += 1
        if limit_records is not None and count >= limit_records:
            return


def iter_mjson_policy_samples(
    roots: Sequence[Path],
    *,
    limit_files: int | None = None,
    limit_records: int | None = None,
    strict: bool = True,
    shuffle_files: bool = False,
    seed: int = 0,
) -> Iterator[PolicySample]:
    """Convert mjson files one by one and yield policy samples without writing JSONL."""
    files = _collect_mjson_files(roots, limit_files=limit_files, shuffle_files=shuffle_files, seed=seed)
    yield from _iter_mjson_policy_samples_from_files(files, limit_records=limit_records, strict=strict)


def _collect_mjson_files(
    roots: Sequence[Path],
    *,
    limit_files: int | None = None,
    shuffle_files: bool = False,
    seed: int = 0,
    balance_years: bool = False,
) -> list[Path]:
    if limit_files is not None and limit_files < 1:
        raise ValueError("limit_files must be positive")
    files: list[Path] = []
    for root in roots:
        files.extend(iter_mjson_files(root))
    files = sorted(dict.fromkeys(files))
    files = order_files(files, shuffle_files=shuffle_files, balance_years=balance_years, seed=seed)
    if limit_files is not None:
        files = files[:limit_files]
    return files


def order_files(files: Sequence[Path], *, shuffle_files: bool, balance_years: bool = False, seed: int) -> list[Path]:
    files = list(files)
    rng = random.Random(seed)
    if balance_years:
        if not shuffle_files:
            raise ValueError("balance_years requires shuffle_files")
        groups: dict[str, list[Path]] = {}
        for path in files:
            year = next((s for s in reversed(path.parts[:-1]) if len(s) == 4 and s.isdigit()), path.parent.name)
            groups.setdefault(year, []).append(path)
        for group in groups.values():
            rng.shuffle(group)
        ordered = []
        while groups:
            years = sorted(groups)
            rng.shuffle(years)
            for year in years:
                ordered.append(groups[year].pop())
                if not groups[year]:
                    del groups[year]
        return ordered
    if shuffle_files:
        rng.shuffle(files)
    return files


def read_policy_file(path: Path, *, strict: bool) -> list[PolicySample]:
    report = ConvertReport()
    try:
        records = convert_file(path, read_events(path), report)
        if strict and report.errors:
            raise RuntimeError(f"{path}: conversion reported error: {report.errors[0]!r}")
        samples = []
        for record in records:
            try:
                samples.append(build_policy_sample(record))
            except SampleFormatError:
                if strict:
                    raise
        return samples
    except Exception:
        if strict:
            raise
        return []
    finally:
        clear_agari_caches()


def _iter_mjson_policy_samples_from_files(
    files: Sequence[Path],
    *,
    limit_records: int | None = None,
    strict: bool = True,
) -> Iterator[PolicySample]:
    if limit_records is not None and limit_records < 1:
        raise ValueError("limit_records must be positive")
    emitted = 0
    report = ConvertReport()
    for file in files:
        report.files += 1
        before_errors = len(report.errors)
        try:
            records = convert_file(file, read_events(file), report)
        except Exception as exc:
            if strict:
                raise RuntimeError(f"{file}: conversion failed: {exc!r}") from exc
            continue
        finally:
            clear_agari_caches()

        if strict and len(report.errors) > before_errors:
            latest = report.errors[before_errors]
            raise RuntimeError(f"{file}: conversion reported error: {latest!r}")
        for record in records:
            try:
                yield build_policy_sample(record)
            except SampleFormatError:
                if strict:
                    raise
                continue
            emitted += 1
            if limit_records is not None and emitted >= limit_records:
                return


class JsonlPolicyDataset(IterableDataset):
    """IterableDataset for converter JSONL records."""

    def __init__(self, paths: Sequence[Path], *, vocab: MahjongVocab, limit_records: int | None = None,
                 resume_cursors: dict[int, dict] | None = None, next_worker: int = 0, repeat: bool = False) -> None:
        self.paths = list(paths)
        self.vocab = vocab
        self.limit_records = limit_records
        self.resume_cursors = resume_cursors or {}
        self.next_worker = next_worker
        self.repeat = repeat

    def __iter__(self) -> Iterator[TokenizedSample]:
        worker = get_worker_info()
        workers = worker.num_workers if worker else 1
        worker_id = (worker.id + self.next_worker) % workers if worker else 0
        paths = self.paths[worker_id::workers]
        if not paths:
            return
        cursor = self.resume_cursors.get(worker_id, {})
        epoch, offset = cursor.get("epoch", 0), cursor.get("index", 0)
        while True:
            seen = 0
            for index, sample in enumerate(iter_jsonl_policy_samples(paths, limit_records=self.limit_records)):
                seen += 1
                if index < offset:
                    continue
                position = {"worker_id": worker_id, "epoch": epoch, "index": index + 1}
                yield replace(encode_sample(sample, self.vocab), stream_cursor=position)
            if not self.repeat:
                return
            if not seen:
                raise RuntimeError('no usable JSONL samples in this worker')
            epoch, offset = epoch + 1, 0


class MjsonStreamingPolicyDataset(IterableDataset):
    """IterableDataset that converts mjson logs on the fly into tokenized samples."""

    def __init__(
        self,
        roots: Sequence[Path],
        *,
        vocab: MahjongVocab,
        limit_files: int | None = None,
        limit_records: int | None = None,
        strict: bool = True,
        shuffle_files: bool = False,
        seed: int = 0,
        balance_years: bool = False,
        shuffle_buffer_size: int = 0,
        files: Sequence[Path] | None = None,
        resume_cursors: dict[int, dict] | None = None,
        next_worker: int = 0,
        repeat: bool = False,
    ) -> None:
        self.roots = list(roots)
        self.vocab = vocab
        self.limit_files = limit_files
        self.limit_records = limit_records
        self.strict = strict
        self.shuffle_files = shuffle_files
        self.seed = seed
        self.balance_years = balance_years
        self.shuffle_buffer_size = shuffle_buffer_size
        self.files = list(files) if files is not None else None
        self.resume_cursors = resume_cursors or {}
        self.next_worker = next_worker
        self.repeat = repeat

    def __iter__(self) -> Iterator[TokenizedSample]:
        worker = get_worker_info()
        workers = worker.num_workers if worker else 1
        worker_id = (worker.id + self.next_worker) % workers if worker else 0
        cursor = self.resume_cursors.get(worker_id, {})
        epoch = cursor.get("epoch", 0)
        files = self.files if self.files is not None else _collect_mjson_files(self.roots, limit_files=self.limit_files)
        while True:
            ordered = order_files(files, shuffle_files=self.shuffle_files, balance_years=self.balance_years,
                                  seed=self.seed + epoch)[worker_id::workers]
            if not ordered:
                return
            start_file, start_record = cursor.get("file", 0), cursor.get("record", 0)
            offset = cursor.get("offset", 0)
            emitted = cursor.get("emitted", 0)
            file_index, record_index = start_file, start_record
            cached_file, cached_samples = -1, []
            yielded = False
            # Each chunk has an independent permutation; restoring needs only the current chunk.
            while file_index < len(ordered):
                chunk_start = (file_index, record_index)
                chunk: list[PolicySample] = []
                chunk_size = max(1, self.shuffle_buffer_size)
                while len(chunk) < chunk_size and file_index < len(ordered):
                    if cached_file != file_index:
                        cached_samples = read_policy_file(ordered[file_index], strict=self.strict)
                        cached_file = file_index
                    take = min(chunk_size - len(chunk), len(cached_samples) - record_index)
                    chunk.extend(cached_samples[record_index:record_index + take])
                    record_index += take
                    if record_index == len(cached_samples):
                        file_index, record_index = file_index + 1, 0
                if self.shuffle_buffer_size:
                    random.Random(f"{self.seed}:{epoch}:{worker_id}:{chunk_start}").shuffle(chunk)
                for index in range(offset, len(chunk)):
                    yielded = True
                    emitted += 1
                    if index + 1 == len(chunk):
                        position = {"file": file_index, "record": record_index, "offset": 0}
                    else:
                        position = {"file": chunk_start[0], "record": chunk_start[1], "offset": index + 1}
                    position.update(worker_id=worker_id, epoch=epoch, emitted=emitted)
                    yield replace(encode_sample(chunk[index], self.vocab), stream_cursor=position)
                    if self.limit_records is not None and emitted >= self.limit_records:
                        return
                offset = 0
            if not self.repeat:
                return
            if not yielded and start_file == 0 and start_record == 0:
                raise RuntimeError('no usable mjson samples in this worker')
            epoch += 1
            cursor = {}


def iter_policy_samples(
    paths: Sequence[Path],
    *,
    data_format: str,
    limit_files: int | None = None,
    limit_records: int | None = None,
    strict: bool = True,
    shuffle_files: bool = False,
    seed: int = 0,
) -> Iterable[PolicySample]:
    """Yield policy samples for vocab building from either JSONL or mjson inputs."""
    if data_format == "jsonl":
        return iter_jsonl_policy_samples(paths, limit_records=limit_records)
    if data_format == "mjson":
        return iter_mjson_policy_samples(
            paths,
            limit_files=limit_files,
            limit_records=limit_records,
            strict=strict,
            shuffle_files=shuffle_files,
            seed=seed,
        )
    raise ValueError(f"unknown data_format: {data_format}")
