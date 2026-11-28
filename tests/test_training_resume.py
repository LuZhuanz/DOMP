from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from mjgpt_training.checkpoint import Checkpoint, find_checkpoint
from mjgpt_training.collator import PolicyCollator
from mjgpt_training.dataset import MjsonStreamingPolicyDataset, order_files
from mjgpt_training.model import ModelConfig
from mjgpt_training.samples import build_policy_sample
from mjgpt_training.tokenizer import build_vocab
from mjgpt_training.train import TrainConfig, prepare_training, train
from test_training_samples import make_record


def jsonl_inputs(root: Path) -> list[Path]:
    files = []
    for i in range(4):
        file = root / f"data-{i}.jsonl"
        with file.open('w') as f:
            for j in range(16):
                record = make_record()
                record.update(source_file=str(file), decision_index=j)
                f.write(json.dumps(record) + '\n')
        files.append(file)
    return files


class ResumeAndShuffleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_year_balancing_is_seeded_without_replacement(self):
        files = [Path(f'/data/{year}/{i}.mjson') for year in range(2018, 2025) for i in range(5)]
        ordered = order_files(files, shuffle_files=True, balance_years=True, seed=43)
        self.assertEqual(set(ordered), set(files))
        self.assertEqual(len(ordered), len(files))
        for i in range(0, len(files), 7):
            self.assertEqual({p.parent.name for p in ordered[i:i + 7]}, {str(y) for y in range(2018, 2025)})
        self.assertEqual(ordered, order_files(files, shuffle_files=True, balance_years=True, seed=43))
        self.assertNotEqual(ordered, order_files(files, shuffle_files=True, balance_years=True, seed=44))

    def test_chunk_cursor_restores_suffix_without_replaying_earlier_files(self):
        files = [Path(f'/data/2018/{i}.mjson') for i in range(8)]
        base = build_policy_sample(make_record())
        vocab = build_vocab([base])
        def read_file(path, **kwargs):
            return [replace(base, source=f'{path}#{i}') for i in range(7)]
        common = dict(vocab=vocab, files=files, shuffle_buffer_size=8, seed=43)
        with patch('mjgpt_training.dataset.read_policy_file', side_effect=read_file):
            full = list(MjsonStreamingPolicyDataset([], **common))
        self.assertEqual(len({s.source for s in full}), 56)
        cursor = full[10].stream_cursor
        with patch('mjgpt_training.dataset.read_policy_file', side_effect=read_file) as reader:
            rest = list(MjsonStreamingPolicyDataset([], resume_cursors={0: cursor}, **common))
            self.assertNotIn(files[0], [c.args[0] for c in reader.call_args_list])
        self.assertEqual([s.source for s in rest], [s.source for s in full[11:]])

    def test_multiworker_prefetch_resume_rotates_to_the_next_logical_worker(self):
        root = Path('data-draft')
        files = sorted(root.glob('*.mjson'))[:4]
        if len(files) < 4:
            self.skipTest('data-draft unavailable')
        vocab = build_vocab([build_policy_sample(make_record())])
        common = dict(vocab=vocab, files=files, shuffle_files=True, shuffle_buffer_size=32, seed=43)
        def loader(**kwargs):
            return DataLoader(MjsonStreamingPolicyDataset([], **common, **kwargs), batch_size=2, num_workers=2,
                              collate_fn=PolicyCollator(pad_id=vocab.pad_id),
                              generator=torch.Generator().manual_seed(43))
        iterator = iter(loader())
        cursors = {}
        for _ in range(3):
            batch = next(iterator)
            cursors.update(batch.stream_cursors)
            last = next(reversed(batch.stream_cursors))
        expected = [next(iterator).sources for _ in range(5)]
        del iterator
        resumed = iter(loader(resume_cursors=cursors, next_worker=(last + 1) % 2))
        actual = [next(resumed).sources for _ in range(5)]
        del resumed
        self.assertEqual(actual, expected)

    def test_cursor_at_epoch_boundary_resumes_the_next_epoch(self):
        base = build_policy_sample(make_record())
        vocab = build_vocab([base])
        samples = [replace(base, source=f'/data/2018/game.mjson#{i}') for i in range(3)]
        common = dict(vocab=vocab, files=[Path('/data/2018/game.mjson')], shuffle_buffer_size=2,
                      seed=43, repeat=True)
        with patch('mjgpt_training.dataset.read_policy_file', return_value=samples):
            iterator = iter(MjsonStreamingPolicyDataset([], **common))
            first = [next(iterator) for _ in range(3)]
            expected = [next(iterator).source for _ in range(5)]
            resumed = iter(MjsonStreamingPolicyDataset([], resume_cursors={0: first[-1].stream_cursor}, **common))
            actual = [next(resumed).source for _ in range(5)]
        self.assertEqual(expected, actual)

    def test_resumed_updates_match_continuous_training_with_dropout_and_workers(self):
        preset = ModelConfig.preset
        def dropout_preset(*args, **kwargs):
            return replace(preset(*args, **kwargs), dropout=0.2)
        with tempfile.TemporaryDirectory() as tmp, patch('mjgpt_training.train.ModelConfig.preset', side_effect=dropout_preset):
            root = Path(tmp)
            inputs = jsonl_inputs(root)
            for workers in (0, 2):
                with self.subTest(workers=workers):
                    common = dict(inputs=inputs, data_format='jsonl', model_size='debug', batch_size=2,
                                  device='cpu', seed=43, num_workers=workers, log_every=100)
                    continuous, partial, resumed = [root / f'{name}-{workers}' for name in ('full', 'partial', 'resumed')]
                    train(TrainConfig(output_dir=continuous, max_steps=6, **common))
                    train(TrainConfig(output_dir=partial, max_steps=3, save_every=3, **common))
                    result = train(TrainConfig(output_dir=resumed, max_steps=6,
                        resume_from=partial / 'checkpoints/step_3_model.pt', **common))
                    self.assertEqual((result.steps, result.samples), (6, 12))
                    a = torch.load(continuous / 'model.pt', weights_only=True)
                    b = torch.load(resumed / 'model.pt', weights_only=True)
                    self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
                    last = json.loads((resumed / 'train.log.jsonl').read_text().splitlines()[-1])
                    self.assertEqual(last['session_samples'], 6)

    def test_latest_complete_checkpoint_selection_ignores_partial_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for checkpoint, step in [(Checkpoint(root), 2), (Checkpoint(root / 'checkpoints', 'step_3_'), 3)]:
                checkpoint.directory.mkdir(exist_ok=True)
                for name in ['model.pt', 'optimizer.pt', 'model_config.json']:
                    checkpoint.path(name).write_text('{}')
                checkpoint.path('train_state.json').write_text(json.dumps({'steps': step}))
            (root / 'checkpoints/step_99_train_state.json').write_text('{"steps":99}')
            self.assertEqual(find_checkpoint(root).prefix, 'step_3_')
            (root / 'train_state.json').write_text('{"steps":4}')
            (root / 'save.pending').touch()
            self.assertEqual(find_checkpoint(root).prefix, 'step_3_')

    def test_legacy_resume_requires_explicit_reset_and_prepare_does_not_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = jsonl_inputs(root)
            common = dict(inputs=files, data_format='jsonl', model_size='debug', batch_size=2, device='cpu')
            source = root / 'source'
            train(TrainConfig(output_dir=source, max_steps=1, **common))
            state = json.loads((source / 'train_state.json').read_text())
            del state['data_stream']
            (source / 'train_state.json').write_text(json.dumps(state))
            config = TrainConfig(output_dir=root / 'new-stage', max_steps=3, resume_from=source, **common)
            with self.assertRaisesRegex(ValueError, 'legacy checkpoint'):
                prepare_training(config)
            before = torch.load(source / 'model.pt', weights_only=True)
            with patch('torch.optim.AdamW.step', side_effect=AssertionError('optimizer update during prepare')):
                report = prepare_training(replace(config, reset_data_stream=True))
            after = torch.load(source / 'model.pt', weights_only=True)
            self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))
            self.assertFalse(report['training_started'])
            self.assertEqual(report['optimizer_updates'], 0)
            self.assertFalse((config.output_dir / 'model.pt').exists())

    def test_changed_sampling_settings_require_a_new_data_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(inputs=jsonl_inputs(root), data_format='jsonl', batch_size=2, device='cpu')
            train(TrainConfig(output_dir=root / 'source', max_steps=1, **common))
            with self.assertRaisesRegex(ValueError, 'sampling/batch/worker'):
                prepare_training(TrainConfig(output_dir=root / 'next', max_steps=3,
                    resume_from=root / 'source', seed=99, **common))

    def test_existing_training_log_is_not_overwritten_by_a_fresh_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / 'train.log.jsonl'
            log.write_text('existing progress\n')
            with self.assertRaisesRegex(FileExistsError, 'already contains training progress'):
                train(TrainConfig(inputs=[], data_format='jsonl', output_dir=root))
            self.assertEqual(log.read_text(), 'existing progress\n')

    def test_precision_resolution_for_p40_4090_and_cpu(self):
        from mjgpt_training.train import _resolve_precision
        self.assertEqual(_resolve_precision(torch.device('cpu'), 'auto'), 'fp32')
        self.assertEqual(_resolve_precision(torch.device('cpu'), 'fp32'), 'fp32')
        with self.assertRaisesRegex(ValueError, 'bf16 requires'):
            _resolve_precision(torch.device('cpu'), 'bf16')
        for capability, expected in [((6, 1), 'fp32'), ((8, 9), 'bf16')]:
            with patch('torch.cuda.get_device_capability', return_value=capability):
                self.assertEqual(_resolve_precision(torch.device('cuda'), 'auto'), expected)
        with patch('torch.cuda.get_device_capability', return_value=(6, 1)):
            with self.assertRaisesRegex(ValueError, 'bf16 requires'):
                _resolve_precision(torch.device('cuda'), 'bf16')

    def test_cosine_lr_schedule_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = jsonl_inputs(root)
            common = dict(
                inputs=inputs, data_format='jsonl', model_size='debug', batch_size=2,
                device='cpu', seed=43, log_every=1, lr=1e-3, lr_schedule='cosine',
                min_lr=1e-4, lr_warmup_steps=2,
            )
            continuous = root / 'continuous'
            partial = root / 'partial'
            resumed = root / 'resumed'
            train(TrainConfig(output_dir=continuous, max_steps=6, **common))
            train(TrainConfig(output_dir=partial, max_steps=3, save_every=3, **common))
            # Passing the same --lr on resume continues the saved cosine schedule seamlessly.
            train(TrainConfig(output_dir=resumed, max_steps=6,
                              resume_from=partial / 'checkpoints/step_3_model.pt', **common))
            full_lrs = [json.loads(line)['learning_rate'] for line in (continuous / 'train.log.jsonl').read_text().splitlines()]
            part_lrs = [json.loads(line)['learning_rate'] for line in (partial / 'train.log.jsonl').read_text().splitlines()]
            res_lrs = [json.loads(line)['learning_rate'] for line in (resumed / 'train.log.jsonl').read_text().splitlines()]
            self.assertAlmostEqual(full_lrs[0], 5e-4)
            self.assertAlmostEqual(full_lrs[1], 1e-3)
            self.assertAlmostEqual(full_lrs[-1], 1e-4)
            self.assertEqual(part_lrs + res_lrs, full_lrs)
            a = torch.load(continuous / 'model.pt', weights_only=True)
            b = torch.load(resumed / 'model.pt', weights_only=True)
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            # New stage from a checkpoint with an explicit new LR starts a fresh cosine curve.
            new_stage = root / 'new_stage'
            report = prepare_training(TrainConfig(
                output_dir=new_stage, max_steps=8, resume_from=partial / 'checkpoints/step_3_model.pt',
                **{**common, 'lr': 2e-4, 'min_lr': None, 'lr_warmup_steps': 0},
            ))
            self.assertEqual(report['lr_schedule']['start_step'], 3)
            self.assertEqual(report['lr_schedule']['end_step'], 8)
            self.assertAlmostEqual(report['lr_schedule']['peak_lr'], 2e-4)
            self.assertAlmostEqual(report['lr_schedule']['min_lr'], 2e-5)

    def test_cuda_auto_bf16_smoke(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability('cuda')[0] < 8:
            self.skipTest('Ampere/Ada CUDA device required for bf16 smoke test')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'bf16-run'
            result = train(TrainConfig(
                inputs=jsonl_inputs(root), data_format='jsonl', output_dir=out,
                model_size='debug', batch_size=2, max_steps=2, device='cuda',
                precision='auto', lr=1e-4, lr_schedule='cosine', log_every=1,
            ))
            self.assertEqual(result.steps, 2)
            self.assertTrue(torch.isfinite(torch.tensor(result.final_loss)))
            rows = [json.loads(line) for line in (out / 'train.log.jsonl').read_text().splitlines()]
            self.assertEqual(rows[-1]['precision'], 'bf16')
            self.assertAlmostEqual(rows[-1]['learning_rate'], 1e-5)


if __name__ == '__main__':
    unittest.main()
