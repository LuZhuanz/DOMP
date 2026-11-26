from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
import torch

from mjgpt_training.model import MahjongPolicyModel, ModelConfig
from mjgpt_training.tokenizer import build_fixed_vocab
from mjgpt_training.collator import PolicyCollator
from mjgpt_rl.model import MahjongActorCritic, model_inputs
from mjgpt_rl.grp import GlobalRewardPredictor, PERMUTATIONS, RANK_REWARDS, load_grp, round_feature
from mjgpt_rl.grp_data import extract_game, prepare_data, train_grp, validate_grp
from mjgpt_rl.trajectory import Decision, Episode, assign_rewards, compute_returns
from mjgpt_rl.ppo import PPOConfig, make_optimizer, ppo_update, check_behavior
from mjgpt_rl.checkpoint import save_checkpoint, restore_checkpoint, load_actor, resolve_checkpoint, retain_checkpoints
from mjgpt_rl.evaluate import paired_bootstrap


def tiny():
    vocab = build_fixed_vocab()
    config = ModelConfig(vocab_size=len(vocab.id_to_token), n_layers=1, n_heads=2,
                         hidden_size=16, intermediate_size=32, scorer_hidden_size=16, dropout=.3)
    model = MahjongActorCritic(MahjongPolicyModel(config)).eval()
    return model, vocab, PolicyCollator(pad_id=vocab.pad_id)


def decision(model, collator, actions=2, value=None):
    record = Decision([2, 4, 3], 2, list(range(actions)), 0, [], [], 0., 1, 0,
                      ['a'] * actions, 'DISCARD')
    with torch.inference_mode():
        output = model(**model_inputs(collator([record.sample()]), 'cpu'))
    record.old_log_probs = output.logits[0].log_softmax(-1).tolist()
    record.reference_log_probs = list(record.old_log_probs)
    record.old_value = float(output.values[0]) if value is None else value
    return record


def events():
    return [dict(type='start_game'),
            dict(type='start_kyoku', bakaze='E', kyoku=1, honba=0, kyotaku=0,
                 oya=0, scores=[25000] * 4),
            dict(type='hora', actor=0, target=1, deltas=[8000, -8000, 0, 0]),
            dict(type='end_kyoku'),
            dict(type='start_kyoku', bakaze='S', kyoku=4, honba=1, kyotaku=0,
                 oya=3, scores=[33000, 17000, 25000, 25000]),
            dict(type='ryukyoku', deltas=[0] * 4), dict(type='end_kyoku'), dict(type='end_game')]


class RLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)

    def test_feature_refactor_is_exact_and_value_head_zero(self):
        model, _, collator = tiny()
        records = [decision(model, collator), decision(model, collator, actions=1)]
        batch = model_inputs(collator([r.sample() for r in records]), 'cpu')
        output = model(**batch)
        self.assertTrue(torch.equal(output.logits, model.policy(**batch).logits))
        self.assertTrue(torch.equal(output.values, torch.zeros(2)))
        self.assertEqual(check_behavior(model, records, collator), 0.)
        self.assertEqual(model.policy.state_dict().keys(), copy.deepcopy(model.policy).state_dict().keys())

    def test_grp_permutations_marginals_and_terminal_correction(self):
        model = GlobalRewardPredictor(hidden_size=8)
        ranks = torch.tensor(PERMUTATIONS)
        self.assertEqual(model.labels(ranks).tolist(), list(range(24)))
        logits = torch.full((24, 24), -100.)
        logits.fill_diagonal_(100.)
        matrix = model.rank_probabilities(logits)
        self.assertTrue(torch.equal(matrix.argmax(-1), ranks))
        self.assertTrue(torch.allclose(matrix.sum(-1), torch.ones(24, 4)))
        features = [round_feature(e) for e in events() if e['type'] == 'start_kyoku']
        for rank in range(1, 5):
            rewards, probabilities, values = model.rewards(features, 0, rank)
            self.assertAlmostEqual(sum(rewards), RANK_REWARDS[rank - 1] - values[0], places=6)
            self.assertEqual(len(probabilities), 2)
        self.assertEqual(features[1][:3], [7., 1., 0.])

    def test_complete_game_labels_ties_and_no_leakage(self):
        game = extract_game(events())
        self.assertEqual(game.ranks, [0, 3, 1, 2])
        changed = copy.deepcopy(events())
        changed[1]['tehais'] = [['?'] * 13] * 4
        self.assertEqual(extract_game(changed).features, game.features)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            extract_game(events()[:-1])
        changed = copy.deepcopy(events())
        changed[1]['oya'] = 2
        with self.assertRaisesRegex(ValueError, 'dealer'):
            extract_game(changed)
        changed = copy.deepcopy(events())
        changed[-3]['deltas'] = [-1000, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'allocation'):
            extract_game(changed)

    def test_grp_data_split_and_training_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(6):
                path = root / f'{i}.mjson'
                path.write_text(''.join(json.dumps(e) + '\n' for e in events()))
                paths.append(str(path))
            (root / 'manifest').write_text('\n'.join(paths))
            (root / 'exclude').write_text(paths[0])
            report = prepare_data(root / 'manifest', root / 'data', exclude=root / 'exclude', validation_fraction=.4)
            self.assertEqual(report['training_games'] + report['validation_games'], 5)
            train = set((root / 'data/training_files.txt').read_text().splitlines())
            val = set((root / 'data/validation_files.txt').read_text().splitlines())
            self.assertFalse(train & val)
            self.assertNotIn(paths[0], train | val)
            path = train_grp(root / 'data', root / 'model', epochs=1, batch_size=3)
            model = load_grp(path)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            self.assertGreater(validate_grp(model, root / 'data/validation.jsonl')['samples'], 0)

    def test_reward_boundaries_and_full_mc_targets(self):
        model, _, collator = tiny()
        a, b = decision(model, collator), decision(model, collator, value=.2)
        a.event_index, b.event_index = 2, 5
        episode = Episode('g', 1, 0, 0, 'sft', [a, b], 1, 33000)
        assign_rewards(episode, events())
        compute_returns([episode], gae_lambda=1.)
        self.assertAlmostEqual(a.target, 1.)
        self.assertAlmostEqual(b.target, 1.)
        grp = GlobalRewardPredictor(hidden_size=8)
        assign_rewards(episode, events(), grp)
        self.assertAlmostEqual(sum(d.reward for d in episode.decisions),
                               1. - episode.reward_details['values'][0], places=6)
        self.assertFalse(a.terminated)
        self.assertTrue(b.terminated)
        # No action in either early round: all rewards retained on the existing transition.
        episode.decisions = [b]
        b.event_index = 6
        assign_rewards(episode, events(), grp)
        self.assertAlmostEqual(b.reward, 1. - episode.reward_details['values'][0], places=6)
        restored = Episode.from_dict(episode.to_dict())
        self.assertEqual(restored.to_dict(), episode.to_dict())

    def test_value_warmup_changes_only_head_and_masks_forced_actions(self):
        model, _, collator = tiny()
        records = [decision(model, collator, actions=1), decision(model, collator)]
        for r in records:
            r.target = 1.
            r.advantage = .5
        policy = copy.deepcopy(model.policy.state_dict())
        config = PPOConfig(epochs=2, minibatch_size=2, microbatch_size=1)
        optimizer = torch.optim.AdamW(model.value_head.parameters(), lr=.01)
        ppo_update(model, optimizer, records, collator, config, torch.Generator().manual_seed(1), value_only=True)
        for name, parameter in model.policy.state_dict().items():
            self.assertTrue(torch.equal(parameter, policy[name]))
        self.assertGreater(model.value_head.weight.abs().sum(), 0.)
        self.assertTrue(all(p.requires_grad for p in model.policy.parameters()))
        self.assertFalse(model.training)

    def test_gradient_accumulation_matches_whole_batch_with_forced_actions(self):
        model, _, collator = tiny()
        records = [decision(model, collator, actions=n) for n in (1, 2, 3)]
        for i, r in enumerate(records):
            r.target, r.advantage = .7, float(i)
        other = copy.deepcopy(model)
        a = PPOConfig(epochs=1, minibatch_size=3, microbatch_size=1)
        b = PPOConfig(epochs=1, minibatch_size=3, microbatch_size=3)
        ppo_update(model, torch.optim.SGD(model.parameters(), lr=.001), records, collator, a, torch.Generator().manual_seed(2))
        ppo_update(other, torch.optim.SGD(other.parameters(), lr=.001), records, collator, b, torch.Generator().manual_seed(2))
        for x, y in zip(model.parameters(), other.parameters()):
            self.assertTrue(torch.allclose(x, y, atol=2e-6), float((x - y).abs().max()))

    def test_checkpoint_resume_exact_and_policy_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, vocab, collator = tiny()
            config = PPOConfig(epochs=1, minibatch_size=2, microbatch_size=1)
            optimizer = make_optimizer(model, config)
            generator = torch.Generator().manual_seed(10)
            records = [decision(model, collator), decision(model, collator, actions=1)]
            for r in records:
                r.target, r.advantage = .5, .5
            ppo_update(model, optimizer, records, collator, config, generator)
            save_checkpoint(root, model, vocab, optimizer, dict(completed_rounds=1, rollout_id=1), {}, generator, best=True)
            restored, loaded_vocab = load_actor(resolve_checkpoint(root))
            other_optimizer = make_optimizer(restored, config)
            other_generator = torch.Generator()
            restore_checkpoint(root, restored, other_optimizer, other_generator)
            ppo_update(model, optimizer, records, collator, config, generator)
            ppo_update(restored, other_optimizer, records, collator, config, other_generator)
            for a, b in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(vocab.id_to_token, loaded_vocab.id_to_token)
            # A distinct warmup generation can share PPO round zero without overwriting.
            save_checkpoint(root, model, vocab, optimizer, dict(completed_rounds=1, rollout_id=2), {}, generator)
            retain_checkpoints(root)
            self.assertEqual(len(list((root / 'checkpoints').iterdir())), 2)
            (root / 'checkpoints' / 'round_9999.pending').mkdir()
            self.assertNotIn('pending', str(resolve_checkpoint(root)))

    def test_paired_bootstrap_requires_exact_four_seat_clusters(self):
        a, b = [], []
        for opponent in ('sft', 'heuristic'):
            for seed in (1, 2):
                for seat in range(4):
                    common = dict(opponent=opponent, seed=seed, challenger_seat=seat, status='complete')
                    a.append(dict(**common, ranks=[1] * 4))
                    b.append(dict(**common, ranks=[2] * 4))
        result = paired_bootstrap(a, b, repetitions=100)
        self.assertEqual(result['ci95'], [-1., -1.])
        self.assertEqual(result['independent_seed_clusters'], 2)
        with self.assertRaises(ValueError):
            paired_bootstrap(a[:-1], b[:-1])
        with self.assertRaises(ValueError):
            paired_bootstrap(a, b[:-1])

    def test_batch_collection_matches_behavior_and_has_independent_rng(self):
        from types import SimpleNamespace
        from mjgpt_training.samples import PolicySample
        from mjgpt_rl.collector import RolloutAgent, drive_games
        model, vocab, collator = tiny()
        reference = copy.deepcopy(model.policy).requires_grad_(False)
        sample = PolicySample('<BOS> <LEGAL_ACTIONS> <A0> DISCARD 1m HAND </A0> '
                              '<A1> DISCARD 2m HAND </A1> </LEGAL_ACTIONS> <CHOICE>', 0, 2, 'DISCARD')
        class View:
            def sample(self, *args):
                return sample, 0
        candidates = [object(), object()]
        def game(agent):
            choices = []
            for _ in range(3):
                prediction = yield (agent, View(), None, candidates, 'DISCARD')
                data = dict(prediction.training_data)
                data.pop('policy_version')
                record = Decision(**data, event_index=0, decision_id=0,
                                  candidates=['a', 'b'], decision_type='DISCARD')
                check_behavior(model, [record], collator)
                choices.append(prediction.index)
            return dict(status='complete', choices=choices)
        agents = [RolloutAgent(model, vocab, reference, seed=i, version=2) for i in (5, 6)]
        before = torch.get_rng_state().clone()
        batched = drive_games([game(a) for a in agents])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        solo = [drive_games([game(RolloutAgent(model, vocab, reference, seed=i, version=2))])[0]
                for i in (5, 6)]
        self.assertEqual(batched, solo)

    def test_exact_kl_direction_and_forced_action_actor_mask(self):
        from mjgpt_rl.model import ActorCriticOutput
        from mjgpt_rl.ppo import losses
        model, _, collator = tiny()
        record = decision(model, collator)
        record.old_log_probs = torch.tensor([.8, .2]).log().tolist()
        record.reference_log_probs = torch.tensor([.5, .5]).log().tolist()
        record.target = .3
        record.advantage = 1.
        logits = torch.tensor([[.6, .4]], requires_grad=True).log()
        values = torch.tensor([.2], requires_grad=True)
        policy, value, kl, _, entropy = losses(ActorCriticOutput(logits, values), [record], PPOConfig())
        expected = (.8 * __import__('math').log(.8 / .6) + .2 * __import__('math').log(.2 / .4))
        self.assertAlmostEqual(kl.item(), expected, places=6)
        self.assertAlmostEqual(value.item(), .01, places=6)
        forced = decision(model, collator, actions=1)
        forced.target = 1.
        forced.advantage = 100.
        terms = losses(ActorCriticOutput(torch.tensor([[7.]], requires_grad=True), values),
                       [forced], PPOConfig())
        self.assertEqual(terms[0].item(), 0.)
        self.assertEqual(terms[2].item(), 0.)

    def test_full_controller_interruption_resume_matches_continuous(self):
        from unittest.mock import patch
        from mjgpt_rl.train import RLConfig, train
        from mjgpt_rl.checkpoint import write_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, vocab, collator = tiny()
            source = root / 'sft'
            source.mkdir()
            torch.save(model.policy.state_dict(), source / 'model.pt')
            write_json(source / 'model_config.json', asdict(model.policy.config))
            vocab.save(source / 'vocab.json')
            def evaluation(model, vocab, reference, *, seeds, output_dir, **kwargs):
                output_dir.mkdir(parents=True)
                rank = 2 if output_dir.name == 'baseline' else 1
                rows = []
                for kind in ('heuristic', 'sft'):
                    for seed in seeds:
                        for seat in range(4):
                            ranks = [0] * 4
                            ranks[seat] = rank
                            remaining = iter([r for r in range(1, 5) if r != rank])
                            for p in range(4):
                                if p != seat:
                                    ranks[p] = next(remaining)
                            rows.append(dict(opponent=kind, seed=seed, challenger_seat=seat,
                                             status='complete', ranks=ranks))
                summary = dict(average_rank=float(rank), average_net_score=0.)
                write_json(output_dir / 'results.json', rows)
                write_json(output_dir / 'evaluation.json', summary)
                return rows, summary
            def collect(model, vocab, reference, history, *, output_dir, rollout_id, policy_version, **kwargs):
                output_dir.mkdir()
                episodes = []
                for seat in range(4):
                    records = [decision(model, collator), decision(model, collator, actions=1)]
                    records[-1].reward = RANK_REWARDS[seat]
                    records[-1].terminated = True
                    episodes.append(Episode(str(seat), rollout_id, seat, policy_version, 'sft', records,
                                            seat + 1, 25000))
                return episodes, dict(games=4, decisions=8)
            configs = []
            for name in ('continuous', 'resumed'):
                config = RLConfig.from_dict(dict(sft_run=str(source), output_dir=str(root / name),
                       reward_mode='terminal', rounds=2, development_seed_count=2,
                       minimum_free_bytes=0, warmup_epochs=1, ppo=dict(epochs=1, minibatch_size=4)))
                directory = Path(config.output_dir)
                directory.mkdir()
                write_json(directory / 'prepare.json', dict(ready=True))
                write_json(directory / 'prepared_config.json', asdict(config))
                configs.append(config)
            with patch('mjgpt_rl.train.evaluate_checkpoint', side_effect=evaluation), \
                 patch('mjgpt_rl.train.collect_rollout', side_effect=collect):
                train(configs[0])
            count = 0
            def interrupted(*args, **kwargs):
                nonlocal count
                count += 1
                if count == 3:
                    raise TimeoutError('test interruption')
                return collect(*args, **kwargs)
            with patch('mjgpt_rl.train.evaluate_checkpoint', side_effect=evaluation), \
                 patch('mjgpt_rl.train.collect_rollout', side_effect=interrupted):
                train(configs[1])
            self.assertTrue((root / 'resumed/interrupted.json').exists())
            with patch('mjgpt_rl.train.evaluate_checkpoint', side_effect=evaluation), \
                 patch('mjgpt_rl.train.collect_rollout', side_effect=collect):
                train(configs[1], resume=True)
            a, _ = load_actor(resolve_checkpoint(root / 'continuous'))
            b, _ = load_actor(resolve_checkpoint(root / 'resumed'))
            for left, right in zip(a.parameters(), b.parameters()):
                self.assertTrue(torch.equal(left, right))
            state = json.loads((resolve_checkpoint(root / 'resumed') / 'rl_state.json').read_text())
            self.assertEqual(state['completed_rounds'], 2)
            self.assertEqual(state['rollout_id'], 3)

    @unittest.skipUnless(__import__('importlib.util', fromlist=['find_spec']).find_spec('riichienv'),
                         'riichienv is required for real engine integration')
    def test_real_hanchan_collection_and_legal_action_driver(self):
        from mjgpt_rl.collector import CollectionConfig, collect_rollout
        model, vocab, collator = tiny()
        reference = copy.deepcopy(model.policy).requires_grad_(False)
        grp = GlobalRewardPredictor(hidden_size=8).eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            episodes, stats = collect_rollout(model, vocab, reference, [],
                config=CollectionConfig(min_games=4, min_decisions=1, max_games=4,
                                        parallel_envs=2, keep_replays=4, max_seconds=180),
                output_dir=Path(tmp) / 'rollout', rollout_id=0, policy_version=0, grp=grp)
            self.assertEqual(stats['games'], 4)
            records = compute_returns(episodes)
            self.assertGreater(len(records), 0)
            check_behavior(model, records[:32], collator, tolerance=1e-6)
            self.assertTrue(all(e.decisions[-1].terminated for e in episodes if e.decisions))
            self.assertEqual(sorted(e.seat for e in episodes), [0, 1, 2, 3])

    def test_prepare_does_not_train_or_claim_engine_ready(self):
        from mjgpt_rl.train import RLConfig, prepare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, vocab, _ = tiny()
            source = root / 'sft'
            source.mkdir()
            torch.save(model.policy.state_dict(), source / 'model.pt')
            (source / 'model_config.json').write_text(json.dumps(asdict(model.policy.config)))
            vocab.save(source / 'vocab.json')
            before = (source / 'model.pt').read_bytes()
            config = RLConfig.from_dict(dict(sft_run=str(source), output_dir=str(root / 'rl'), reward_mode='terminal'))
            report = prepare(config)
            self.assertEqual(report['optimizer_updates'], 0)
            self.assertFalse(report['training_started'])
            self.assertFalse(report['ready'])
            self.assertEqual(before, (source / 'model.pt').read_bytes())


if __name__ == '__main__':
    unittest.main()
