import copy
from dataclasses import asdict
import gzip
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mjgpt_rl.checkpoint import load_actor, resolve_checkpoint, write_json
from mjgpt_rl.model import CriticConfig, MahjongActorCritic, model_inputs, resolve_precision
from mjgpt_rl.ppo import PPOConfig, losses
from mjgpt_rl.train import RLConfig, train
from mjgpt_rl.trajectory import Decision, Episode
from mjgpt_training.collator import PolicyCollator
from mjgpt_training.model import MahjongPolicyModel, ModelConfig
from mjgpt_training.tokenizer import build_fixed_vocab, encode_sample


def model_fixture():
    vocab = build_fixed_vocab()
    policy = MahjongPolicyModel(ModelConfig(len(vocab.id_to_token), n_layers=1, n_heads=2,
                                hidden_size=16, intermediate_size=32, scorer_hidden_size=16))
    model = MahjongActorCritic(policy, CriticConfig('detached_privileged', oracle_hidden=8, mlp_hidden=12))
    return model.eval(), vocab, PolicyCollator(pad_id=vocab.pad_id)


def record(length=3):
    return Decision([2]+[4]*(length-2)+[3], length-1, [0, 1], 0, [], [], 0., 0, 0, [],
                    'DISCARD', z_oracle=np.linspace(0., 1., 288, dtype=np.float16))


def old_attention(q, k, v, *, attn_mask, is_causal, dropout_p):
    logits = q @ k.transpose(-2, -1) / q.shape[-1]**.5
    mask = torch.ones(logits.shape[-2:], dtype=torch.bool).tril() if is_causal else attn_mask
    return logits.masked_fill(~mask, torch.finfo(q.dtype).min).softmax(-1) @ v


class V2Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_sdpa_legacy_logits_and_checkpoint_keys(self):
        model, _, collator = model_fixture()
        batch = collator([record().sample(), record(47).sample()])
        inputs = model_inputs(batch, 'cpu')
        self.assertIsNone(inputs['attention_mask'])
        inputs['action_positions'][1] = torch.tensor([1, 2])
        causal_logits = model.policy(**inputs).logits
        torch.testing.assert_close(model.policy(**dict(inputs, attention_mask=batch.attention_mask)).logits, causal_logits)
        left_padding = batch.attention_mask.clone()
        left_padding[1, 0] = False
        for mask in [batch.attention_mask, torch.ones_like(batch.attention_mask), left_padding]:
            inputs['attention_mask'] = mask
            actual = model.policy(**inputs).logits
            with patch('torch.nn.functional.scaled_dot_product_attention', old_attention):
                old = model.policy(**inputs).logits
            self.assertLess((actual-old).abs().max().item(), 1e-5)
        self.assertFalse(any('rope' in name for name in model.policy.state_dict()))
        for capability, expected in [((6, 1), 'fp32'), ((8, 9), 'bf16')]:
            with patch('torch.cuda.get_device_capability', return_value=capability):
                self.assertEqual(resolve_precision('cuda', 'auto'), expected)

    def test_cuda_fp32_tolerance_and_single_post_update_metrics_pass(self):
        from types import SimpleNamespace
        from mjgpt_rl import ppo, train as controller
        model, _, collator = model_fixture()
        for device, precision, override, expected in [
            ('cpu', 'fp32', None, 1e-5),
            ('cuda', 'fp32', None, 1e-4),
            ('cuda', 'bf16', None, .0625),
            ('cuda', 'fp32', 5e-5, 5e-5),
        ]:
            cfg = SimpleNamespace(device=device, behavior_tolerance=override)
            self.assertEqual(controller._tolerance(cfg, SimpleNamespace(precision=precision)), expected)
        rows = [record(4), record(5)]
        for r in rows:
            r.old_log_probs = r.reference_log_probs = np.log([.5, .5]).tolist()
            r.target, r.advantage = .5, .25
        cfg = PPOConfig(epochs=2, minibatch_size=2, microbatch_size=2)
        with patch.object(ppo, 'rollout_metrics', wraps=ppo.rollout_metrics) as metrics:
            stats = ppo.ppo_update(model, ppo.make_optimizer(model, cfg), rows, collator, cfg,
                                   torch.Generator().manual_seed(3), eval_batch_size=4)
        self.assertEqual(metrics.call_count, 1)
        self.assertEqual(metrics.call_args.args[3], 4)
        self.assertIn('critic_explained_variance', stats)
        self.assertIn('ref_kl', stats)

    def test_balanced_grp_parallel_sampling_and_relocated_exclusions(self):
        from mjgpt_rl.grp_data import prepare_data
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root/'dataset'
            event = dict(type='start_kyoku', kyoku=1, bakaze='E', oya=0, scores=[25000]*4, kyotaku=0, honba=0)
            for year, count in [(2018, 20), (2024, 6)]:
                folder = dataset/str(year)
                folder.mkdir(parents=True)
                for i in range(count):
                    (folder/f'{year}-{i}.mjson').write_text(json.dumps(event)+'\n{"type":"end_game"}\n')
            exclude = root/'exclude'
            exclude.write_text('/previous/path/2024-0.mjson\n')
            for workers in (1, 2):
                directory = root/f'run{workers}'
                report = prepare_data(dataset, directory, exclude=exclude, sample_games=10, workers=workers)
                self.assertEqual((report['training_games'], report['validation_games']), (9, 1))
                names = []
                for split in ('training', 'validation'):
                    manifest = f'{split}_files.txt'
                    self.assertEqual((directory/manifest).read_text(), (root/'run1'/manifest).read_text())
                    names.extend(Path(line).name for line in (directory/manifest).read_text().splitlines())
                self.assertEqual(sum(n.startswith('2024') for n in names), 5)
                self.assertNotIn('2024-0.mjson', names)
                self.assertEqual(len(set(names)), 10)

    def test_vectorized_heterogeneous_losses_and_gradients(self):
        from mjgpt_rl.model import ActorCriticOutput
        rows = []
        torch.manual_seed(15)
        logits = torch.randn(4, 5, requires_grad=True)
        values = torch.randn(4, requires_grad=True)
        cfg = PPOConfig()
        expected = [0., 0., 0., 0., 0.]
        for i, n in enumerate([1, 2, 5, 3]):
            r = record(6)
            r.action_positions, r.action = list(range(n)), n-1
            old, ref = [torch.randn(n).log_softmax(-1) for _ in range(2)]
            r.old_log_probs, r.reference_log_probs = old.tolist(), ref.tolist()
            r.target, r.advantage = i/3, i-2.
            rows.append(r)
            expected[1] += (values[i]-r.target)**2
            if n == 1:
                continue
            cur = logits[i, :n].log_softmax(-1)
            ratio = (cur[-1]-old[-1]).exp()
            entropy = -(cur.exp()*cur).sum()
            expected[0] += (-torch.minimum(ratio*r.advantage, ratio.clamp(.8, 1.2)*r.advantage)
                            + cfg.reference_weight*(cur.exp()*(cur-ref)).sum()-cfg.entropy_weight*entropy)
            expected[2] += (old.exp()*(old-cur)).sum()
            expected[3] += ((ratio-1).abs()>.2).float()
            expected[4] += entropy
        actual = losses(ActorCriticOutput(logits, values), rows, cfg)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x.float(), y)
        for grad, other in zip(torch.autograd.grad(actual[0]+actual[1], (logits, values)),
                               torch.autograd.grad(expected[0]+expected[1], (logits, values))):
            torch.testing.assert_close(grad, other)

    @unittest.skipUnless(importlib.util.find_spec('riichienv'), 'requires inference extra')
    def test_native_open_hands_and_oracle_boundary(self):
        from types import SimpleNamespace
        from riichienv import RiichiEnv, HandEvaluator, Meld, MeldType, calculate_shanten, parse_hand
        from mjgpt_inference.adapter import PlayerView
        from mjgpt_rl.oracle import extract_oracle
        groups = [[0, 4, 8], [36, 40, 44], [72, 76, 80], [108, 109, 110]]
        for size in range(5):
            hand = [t for group in groups[:size] for t in group] + [124]
            melds = [Meld(MeldType.Pon if g[0] == 108 else MeldType.Chi, g, True, 3) for g in groups[size:]]
            self.assertEqual(calculate_shanten(hand), 0)
            self.assertEqual(HandEvaluator(hand, melds).get_waits(), [31])
        self.assertEqual(calculate_shanten(parse_hand('147m258p369s1234z')[0]), 6)
        env = RiichiEnv(seed=4)
        seat, obs = next(iter(env.reset().items()))
        model, vocab, collator = model_fixture()
        view = PlayerView(seat)
        view.update(obs)
        kind, candidates = view.candidates(obs)
        sample, _ = view.encoded_sample(kind, candidates, vocab, 512)
        legacy, _ = view.sample(kind, candidates, vocab, 512)
        self.assertEqual(sample, encode_sample(legacy, vocab))
        for i in range(48):
            view.apply_event(dict(type='dahai', actor=i%4, pai='1m', tsumogiri=True))
        view.state.players[(seat+1)%4].river[-1].called_by = seat
        view.state.players[seat].river[-1].riichi_decl = True
        full, _ = view.encoded_sample(kind, candidates, vocab, 512)
        limit = len(full.input_ids) - 10
        cached, trimmed = view.encoded_sample(kind, candidates, vocab, limit)
        legacy, legacy_trim = view.sample(kind, candidates, vocab, limit)
        self.assertGreater(trimmed, 0)
        self.assertEqual(trimmed, legacy_trim)
        self.assertEqual(cached, encode_sample(legacy, vocab))
        fields = ('hands', 'melds', 'dora_indicators', 'riichi_declared', 'riichi_stage', 'missed_agari_doujun',
                  'scores', 'oya', 'round_wind', 'kyoku_idx', 'honba', 'riichi_sticks', 'wall')
        hidden = SimpleNamespace(**{key: getattr(env, key) for key in fields})
        z = extract_oracle(hidden, seat, 69)
        hidden.wall.reverse()
        np.testing.assert_array_equal(extract_oracle(hidden, seat, 69), z)
        other = (seat+1)%4
        hidden.hands[other][0], hidden.wall[0] = hidden.wall[0], hidden.hands[other][0]
        changed = extract_oracle(hidden, seat, 69)
        self.assertFalse(np.array_equal(z[:34], changed[:34]))
        hidden.hands[seat] = parse_hand('123456789m123p11s')[0]
        self.assertEqual(calculate_shanten(hidden.hands[seat]), -1)
        winning = extract_oracle(hidden, seat, 69)
        self.assertEqual(winning[111], 1)
        self.assertEqual(winning[112], -1/8)
        self.assertGreater(winning[113], 0)
        # The same winning hand in the next seat also populates the oracle's wait mask.
        rotated = extract_oracle(hidden, (seat-1) % 4, 69)
        self.assertEqual(rotated[119], 1)
        self.assertEqual(rotated[143+18], 1)
        batch = model_inputs(collator([sample]), 'cpu')
        with torch.no_grad():
            model.value_head.out.weight.normal_()
        output = model(**batch, z_oracle=torch.from_numpy(z[None]))
        alternate = model(**batch, z_oracle=torch.from_numpy(changed[None]))
        torch.testing.assert_close(output.logits, alternate.logits, atol=0, rtol=0)
        self.assertNotEqual(output.values.item(), alternate.values.item())
        output.values.sum().backward()
        self.assertTrue(all(p.grad is None for p in model.policy.parameters()))
        self.assertGreater(model.value_head.oracle[0][0].weight.grad.abs().sum().item(), 0.)

    @unittest.skipUnless(importlib.util.find_spec('riichienv'), 'requires inference extra')
    def test_four_seat_memory_collection(self):
        from mjgpt_rl.collector import CollectionConfig
        from mjgpt_rl.fast_collector import collect_fast, OpponentConfig
        from mjgpt_rl.grp import GlobalRewardPredictor
        model, vocab, _ = model_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)/'rollout'
            episodes, stats = collect_fast(model, vocab, copy.deepcopy(model.policy), [],
                config=CollectionConfig(env_workers=2, envs_per_worker=1, min_games=2,
                                        min_decisions=1, max_games=2, keep_replays=0, offline_batch=32),
                opponents=OpponentConfig(1., 0., 0.), output_dir=directory, rollout_id=0,
                policy_version=5, grp=GlobalRewardPredictor(hidden_size=8).eval())
            self.assertEqual(stats['games'], 2)
            self.assertEqual(sorted(e.seat for e in episodes), [0,0,1,1,2,2,3,3])
            self.assertFalse((directory/'games').exists())
            self.assertFalse((directory/'rollout.pt').exists())
            for e in episodes:
                self.assertEqual(e.policy_version, 5)
                self.assertTrue(e.decisions[-1].terminated)
                r = e.decisions[0]
                self.assertEqual(r.input_ids.dtype, np.int16)
                self.assertEqual(r.z_oracle.dtype, np.float16)
                self.assertAlmostEqual(r.z_oracle[-1], e.reward_details['values'][0], places=3)
                self.assertEqual(len(r.reference_log_probs), len(r.action_positions))

    @unittest.skipUnless(importlib.util.find_spec('riichienv'), 'requires inference extra')
    def test_two_seat_rotation_uses_two_walls(self):
        from mjgpt_rl.collector import CollectionConfig
        from mjgpt_rl.fast_collector import collect_fast, OpponentConfig
        model, vocab, _ = model_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            episodes, _ = collect_fast(model, vocab, copy.deepcopy(model.policy), [],
                config=CollectionConfig(env_workers=2, envs_per_worker=2, min_games=4,
                                        min_decisions=1, max_games=4, keep_replays=0, offline_batch=32),
                opponents=OpponentConfig(0., 1., 0.), output_dir=Path(tmp)/'rollout',
                rollout_id=0, policy_version=0)
            games = {}
            for ep in episodes:
                games.setdefault(ep.game_id, set()).add((ep.seed, ep.seat))
            self.assertEqual(list(games.values()), [
                {(4000000, 0), (4000000, 2)}, {(4000000, 1), (4000000, 3)},
                {(4000001, 0), (4000001, 2)}, {(4000001, 1), (4000001, 3)}])
            # The first learner observation contains the dealt hand on that wall.
            self.assertEqual(len({(ep.seat, ep.decisions[0].input_ids.tobytes()) for ep in episodes}), 8)

    def test_pfsp_wave_limit_preserves_four_rotations(self):
        from mjgpt_rl import fast_collector as fc
        from mjgpt_rl.collector import CollectionConfig
        model, vocab, _ = model_fixture()
        history = [f'history-{i}' for i in range(10)]
        games = []
        def run(jobs, policies, deadline):
            tags = {g.opponent for g in jobs}
            self.assertLessEqual(len(tags), 2)
            self.assertEqual(tags, set(policies) - {'learner', 'sft'})
            games.extend(jobs)
            return [(dict(game_id=g.game_id), [], []) for g in jobs]
        with tempfile.TemporaryDirectory() as tmp, patch.object(fc, 'InferencePool') as pool, patch.object(fc, 'load_policy', return_value=(model.policy, vocab)):
            pool.return_value.run.side_effect = run
            fc.collect_fast(model, vocab, copy.deepcopy(model.policy), history,
                config=CollectionConfig(env_workers=1, envs_per_worker=13, min_games=52, max_games=52,
                                        min_decisions=0, keep_replays=0),
                opponents=fc.OpponentConfig(0., 0., 1., non_selfplay_learner_seats=1),
                output_dir=Path(tmp)/'rollout', rollout_id=0, policy_version=2)
        self.assertGreater(len({g.opponent for g in games}), 1)
        for i in range(0, len(games), 4):
            group = games[i:i+4]
            self.assertEqual(len({(g.seed, g.opponent) for g in group}), 1)
            self.assertEqual([g.learners for g in group], [(0,), (1,), (2,), (3,)])

    def test_aux_probe_exercises_backward_and_snapshots_manifest(self):
        from mjgpt_rl import ppo, train as controller
        from mjgpt_rl.sft_aux import AuxiliaryStream
        from mjgpt_training.samples import PolicySample
        model, vocab, _ = model_fixture()
        r = record()
        r.terminated, r.reward = True, 1.
        r.old_log_probs = r.reference_log_probs = np.log([.5, .5]).tolist()
        episode = Episode('g', 1, 0, 0, 'selfplay', [r], 1, 30000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = root/'inputs.txt'
            sources.write_text('one.mjson\nheld.mjson\n' + str(root/'two.mjson') + '\n')
            excluded = root/'exclude.txt'
            excluded.write_text('/old/path/held.mjson\n')
            config = RLConfig.from_dict(dict(sft_run='', output_dir=str(root/'run'), reward_mode='terminal',
                minimum_free_bytes=0, collection=dict(env_workers=1, offline_batch=7),
                critic=asdict(model.critic_config),
                sft_aux=dict(enabled=True, inputs=[str(sources)], exclude_manifest=str(excluded),
                             every_optimizer_steps=100, batch_size=2, shuffle_buffer_size=2)))
            sample = PolicySample('<BOS> <LEGAL_ACTIONS> <A0> PASS </A0> <A1> DISCARD </A1> '
                                  '</LEGAL_ACTIONS> <CHOICE>', 0, 2, 'DISCARD')
            reads = []
            def read(path, *, strict):
                reads.append(path.name)
                return [sample]
            with patch.object(controller, '_load', return_value=(model, vocab, copy.deepcopy(model.policy), None)), \
                 patch.object(controller, '_collect', return_value=([episode], dict(behavior_log_prob_error=0.))), \
                 patch.object(controller, 'importlib'), \
                 patch('mjgpt_training.dataset.read_policy_file', side_effect=read), \
                 patch('mjgpt_rl.sft_aux.iter_mjson_files', side_effect=AssertionError('unexpected scan')), \
                 patch.object(ppo, 'rollout_metrics', wraps=ppo.rollout_metrics) as metrics:
                report = controller.prepare(config, probe_games=4)
                self.assertTrue(report['ready'])
                self.assertGreater(report['probe_update']['sft_aux_loss'], 0.)
                self.assertEqual(metrics.call_args.args[3], 7)
                self.assertCountEqual(reads, ['one.mjson', 'two.mjson'])
                snapshot = root/'run'/report['sft_aux_manifest']
                self.assertEqual(snapshot.read_text().splitlines(), [str(root/'one.mjson'), str(root/'two.mjson')])
                sources.unlink()
                stream = AuxiliaryStream(config.sft_aux, vocab, config.seed, manifest=snapshot)
                first = next(stream.samples)
                resumed = AuxiliaryStream(config.sft_aux, vocab, config.seed, cursor=first.stream_cursor, manifest=snapshot)
                self.assertEqual(next(resumed.samples), next(stream.samples))
                # Normal training can initialize from the prepared snapshot even after removing the input manifest.
                with patch.object(controller, 'evaluate_checkpoint', side_effect=TimeoutError('end test at baseline')):
                    self.assertIsNone(train(config))
                config.output_dir = str(root/'bad')
                with self.assertRaises(FileNotFoundError):
                    controller.prepare(config, probe_games=4)

    def test_sigterm_resume_privileged_aux_and_tier_schedule(self):
        # Interrupt during an uncommitted PPO update, after consuming its next auxiliary batch.
        from mjgpt_rl import train as controller
        actual_update = controller.ppo_update
        model, vocab, collator = model_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'sft'
            source.mkdir()
            torch.save(model.policy.state_dict(), source/'model.pt')
            write_json(source/'model_config.json', asdict(model.policy.config))
            vocab.save(source/'vocab.json')
            excluded = root/'exclude'
            excluded.write_text('/old/location/held.mjson\n')
            aux = root/'samples.jsonl.gz'
            with gzip.open(aux, 'wt') as stream:
                for i in range(9):
                    name = 'held' if i%2 == 0 else 'train'
                    row = dict(source_file=f'{name}.mjson', decision_index=i, decision_type='DISCARD',
                               choice_id=f'A{i%2}', legal_actions=[dict(id='A0', text='X'), dict(id='A1', text='Y')],
                               state_text='<BOS> <LEGAL_ACTIONS> <A0> PASS </A0> <A1> DISCARD </A1> </LEGAL_ACTIONS> <CHOICE>')
                    stream.write(json.dumps(row)+'\n')
            def collection(actor, vocab, ref, history, *, output_dir, rollout_id, policy_version, **kwargs):
                output_dir.mkdir()
                rows = [record(n) for n in [3, 4, 5, 6]]
                for r in rows:
                    batch = model_inputs(collator([r.sample()]), 'cpu')
                    output = actor(**batch, z_oracle=torch.from_numpy(r.z_oracle[None]))
                    r.old_log_probs = output.logits[0].log_softmax(-1).detach().tolist()
                    r.reference_log_probs = ref(**batch).logits[0].log_softmax(-1).tolist()
                    r.old_value = output.values.item()
                rows[-1].terminated, rows[-1].reward = True, 1.
                return [Episode('g', 1, 0, policy_version, 'selfplay', rows, 1, 30000)], dict(games=1, decisions=4, opponents={})
            real_evaluation = controller.evaluate_checkpoint
            def evaluate(policy, vocab, ref, *, seeds, output_dir, **kwargs):
                self.assertIsInstance(policy, MahjongPolicyModel)
                rank = {'baseline': 3, 'fast_0001': 2, 'round_0001': 2, 'round_0002': 1}[output_dir.name]
                def play(jobs, policies, deadline):
                    played_seeds.setdefault(output_dir.name, []).extend(j.seed for j in jobs)
                    return [(dict(game_id=j.game_id, opponent=j.opponent, seed=j.seed, challenger_seat=j.learners[0],
                                  ranks=[rank]*4, scores=[25000]*4, status='complete'), [], []) for j in jobs]
                with patch('mjgpt_rl.fast_collector.InferencePool') as pool:
                    pool.return_value.run.side_effect = play
                    return real_evaluation(policy, vocab, ref, seeds=seeds, output_dir=output_dir, **kwargs)
            checkpoints = []
            for cut in (False, True):
                played_seeds = {}
                run = root/str(cut)
                run.mkdir()
                config = RLConfig.from_dict(dict(sft_run=str(source), output_dir=str(run), max_rounds=2,
                    wall_seconds=None, reward_mode='terminal', minimum_free_bytes=0,
                    collection=dict(env_workers=1, min_games=1, max_games=1),
                    critic=dict(mode='detached_privileged', warmup_min_games=1, warmup_epochs=1, oracle_hidden=8, mlp_hidden=12),
                    ppo=dict(epochs=1, minibatch_size=2, microbatch_size=2, adaptive_ref_kl=True),
                    evaluation=dict(fast_every_rounds=1, full_every_rounds=2, fast_seed_count=1,
                                    full_seed_count=2, milestone_every_rounds=1),
                    sft_aux=dict(enabled=True, inputs=[str(aux)], exclude_manifest=str(excluded), batch_size=2, every_optimizer_steps=1)))
                write_json(run/'prepare.json', dict(ready=True))
                write_json(run/'prepared_config.json', asdict(config))
                calls = 0
                def update(*args, **kwargs):
                    nonlocal calls
                    self.assertEqual(kwargs['eval_batch_size'], config.collection.offline_batch)
                    result = actual_update(*args, **kwargs)
                    calls += 1
                    if cut and calls==3:
                        signal.raise_signal(signal.SIGTERM)
                    return result
                with patch.object(controller, 'collect_fast', side_effect=collection), patch.object(controller, 'evaluate_checkpoint', side_effect=evaluate), patch.object(controller, 'ppo_update', side_effect=update):
                    train(config)
                    if cut:
                        self.assertEqual(json.loads((resolve_checkpoint(run)/'rl_state.json').read_text())['completed_rounds'], 1)
                        train(config, resume=True)
                path = resolve_checkpoint(run)
                self.assertTrue((run/'evaluation/round_0001').exists())
                self.assertFalse((run/'evaluation/fast_0002').exists())
                self.assertEqual(played_seeds['fast_0001'], [2000000]*8)
                self.assertEqual(played_seeds['round_0001'], [2000001]*8)
                self.assertCountEqual(played_seeds['round_0002'], [2000000, 2000001]*8)
                latest_row = json.loads((run/'train.log.jsonl').read_text().splitlines()[-1])
                self.assertEqual(latest_row['fast_evaluation']['games'], 8)
                self.assertEqual(latest_row['evaluation']['games'], 16)
                self.assertEqual(json.loads((path/'rl_state.json').read_text())['fast_best_label'], 'round_0002')
                self.assertTrue((run/'milestones/actor_0002/model.pt').is_file())
                self.assertFalse((run/'milestones/actor_0002/value_head.pt').exists())
                checkpoints.append((load_actor(path)[0], json.loads((path/'rl_state.json').read_text())))
            (left, a), (right, b) = checkpoints
            for k in ('completed_rounds', 'sft_cursor', 'sft_steps', 'reference_weight', 'rollout_id'):
                self.assertEqual(a[k], b[k])
            self.assertEqual(a['sft_steps'], 4)
            self.assertEqual(a['sft_cursor'], dict(worker_id=0, epoch=1, index=8))
            for x, y in zip(left.parameters(), right.parameters()):
                self.assertTrue(torch.equal(x, y))

    def test_custom_rank_rewards_and_sft_selection(self):
        from mjgpt_rl.grp import GlobalRewardPredictor, TENHOU_7D_REWARDS
        from mjgpt_rl.train import _selection
        from mjgpt_rl.trajectory import assign_round_rewards

        grp = GlobalRewardPredictor(hidden_size=16, num_layers=1).eval()
        starts = [(0, dict(bakaze='E', kyoku=1, honba=0, kyotaku=0, scores=[25000]*4)),
                  (10, dict(bakaze='S', kyoku=1, honba=1, kyotaku=0, scores=[32000, 26000, 24000, 18000]))]
        decisions = [record(), record()]
        decisions[0].event_index, decisions[1].event_index = 2, 12
        ep = Episode('g1', 1, 0, 0, 'sft', decisions, rank=4, score=12000)
        assign_round_rewards(ep, starts, grp, rank_rewards=TENHOU_7D_REWARDS)
        values = ep.reward_details['values']
        self.assertAlmostEqual(sum(d.reward for d in decisions), TENHOU_7D_REWARDS[3] - values[0], places=6)
        self.assertEqual(ep.reward_details['terminal_reward'], -1.0)

        baseline = dict(average_rank=2.17, average_net_score=5000.0,
                        opponents=dict(heuristic=dict(average_rank=1.84, average_net_score=10000.0, rank_rates=[.45, .30, .20, .05]),
                                       sft=dict(average_rank=2.50, average_net_score=0.0, rank_rates=[.25, .25, .25, .25])))
        drifted = dict(average_rank=2.12, average_net_score=5800.0,
                       opponents=dict(heuristic=dict(average_rank=1.72, average_net_score=11400.0, rank_rates=[.53, .26, .16, .05]),
                                      sft=dict(average_rank=2.52, average_net_score=200.0, rank_rates=[.275, .20, .255, .27])))
        balanced = dict(average_rank=2.13, average_net_score=5000.0,
                        opponents=dict(heuristic=dict(average_rank=1.83, average_net_score=9600.0, rank_rates=[.42, .36, .20, .02]),
                                       sft=dict(average_rank=2.43, average_net_score=450.0, rank_rates=[.26, .273, .242, .225])))
        base_key, base_rank = _selection(baseline, 'sft_reward', TENHOU_7D_REWARDS, 0)
        drift_key, drift_rank = _selection(drifted, 'sft_reward', TENHOU_7D_REWARDS, 24)
        bal_key, bal_rank = _selection(balanced, 'sft_reward', TENHOU_7D_REWARDS, 4)
        self.assertEqual(base_rank, 2.50)
        self.assertEqual(drift_rank, 2.52)
        self.assertEqual(bal_rank, 2.43)
        self.assertFalse(drift_key < base_key)
        self.assertTrue(bal_key < base_key)

        cfg_path = Path(__file__).parents[1] / 'configs' / 'rl.v2.p40.615k.v21.json'
        cfg = RLConfig.from_dict(json.loads(cfg_path.read_text()))
        self.assertEqual(cfg.evaluation.selection_metric, 'sft_reward')
        self.assertEqual(cfg.rank_rewards, [2 / 3, 1 / 3, 0.0, -1.0])
        bad = json.loads(cfg_path.read_text())
        bad['rank_rewards'] = [1.0, 1.0, 0.0, -1.0]
        with self.assertRaises(ValueError):
            RLConfig.from_dict(bad)


if __name__ == '__main__':
    unittest.main()
