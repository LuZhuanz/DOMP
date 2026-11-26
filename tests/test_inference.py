from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mjgpt_inference.runner import read_jsonl, summarize, write_json, write_jsonl


HAS_ENGINE = importlib.util.find_spec("riichienv") is not None


class ReportTests(unittest.TestCase):
    def test_multiple_ron_is_one_deal_in_and_failed_games_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "games" / "game"
            p.mkdir(parents=True)
            result = {"game_id": "game", "status": "complete", "agents": ["a", "b", "c", "d"],
                      "scores": [15000, 30000, 30000, 25000], "ranks": [4, 1, 2, 3],
                      "elapsed_seconds": 1, "decisions": 10}
            write_json(p / "result.json", result)
            write_jsonl(p / "events.mjai.jsonl", [
                {"type": "start_kyoku"}, {"type": "hora", "actor": 1, "target": 0},
                {"type": "hora", "actor": 2, "target": 0},
            ])
            failed = root / "games" / "failed"
            failed.mkdir()
            write_json(failed / "result.json", {**result, "status": "failed"})
            summary = summarize(root)
            self.assertEqual(summary["complete_games"], 1)
            self.assertEqual(summary["failed_games"], 1)
            self.assertEqual(summary["agents"]["a"]["deal_ins"], 1)
            self.assertEqual(summary["agents"]["a"]["deal_in_rate"], 1)
            self.assertEqual(summary["agents"]["a"]["games"], 1)

    def test_embedded_json_cannot_close_script_tag(self):
        from mjgpt_inference.report import embed_json
        value = {"name": "</script><script>alert(1)</script>"}
        encoded = embed_json(value)
        self.assertNotIn("</script>", encoded)
        self.assertEqual(json.loads(encoded), value)


@unittest.skipUnless(HAS_ENGINE, "install the inference extra for engine integration tests")
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def test_observation_projection_hides_opponent_hands_and_future(self):
        from riichienv import RiichiEnv
        from mjgpt_inference.adapter import PlayerView
        from mjgpt_training.tokenizer import build_fixed_vocab
        env = RiichiEnv(seed=42)
        obs = env.reset()[0]
        view = PlayerView(0)
        view.update(obs)
        typ, candidates = view.candidates(obs)
        vocab = build_fixed_vocab()
        original, _ = view.sample(typ, candidates, vocab, 512)
        for pid in (1, 2, 3):
            self.assertEqual(view.state.players[pid].hand, [])
            view.state.players[pid].hand = ["7z"] * 13
            view.state.players[pid].draw = "6z"
        changed, _ = view.sample(typ, candidates, vocab, 512)
        self.assertEqual(original.input_text, changed.input_text)
        self.assertTrue(original.input_text.endswith("<CHOICE>"))
        self.assertNotIn("<EXECUTE>", original.input_text)

    def test_red_tiles_and_duplicate_discard_sources(self):
        from riichienv import Action, ActionType
        from mjgpt_inference.adapter import PlayerView
        obs = SimpleNamespace(
            drawn_tile=17, forced_tedashi=False, hand=[16, 17, 18],
            legal_actions=lambda: [Action(ActionType.DISCARD, t) for t in (16, 17, 18)],
        )
        _, candidates = PlayerView(0).candidates(obs)
        self.assertEqual({c.action.text for c in candidates},
                         {"DISCARD 5mr HAND", "DISCARD 5m TSUMOGIRI", "DISCARD 5m HAND"})

    def test_riichi_expands_into_tenpai_discard_candidates(self):
        from riichienv import Action, ActionType, parse_hand, HandEvaluator
        from mjgpt_inference.adapter import PlayerView
        tiles, _ = parse_hand("123m123p123s111z22z")
        obs = SimpleNamespace(
            drawn_tile=tiles[-1], forced_tedashi=False, hand=tiles, melds=[[], [], [], []],
            legal_actions=lambda: [Action(ActionType.DISCARD, t) for t in tiles] + [Action(ActionType.RIICHI)],
        )
        _, candidates = PlayerView(0).candidates(obs)
        reaches = [c for c in candidates if c.action.kind == "RIICHI"]
        self.assertTrue(reaches)
        for c in reaches:
            after = list(tiles)
            after.remove(c.followup_tile)
            self.assertTrue(HandEvaluator(after, []).is_tenpai())
            self.assertTrue(c.action.text.startswith("RIICHI DISCARD "))

    def test_meld_kan_and_rob_kan_action_texts(self):
        from riichienv import Action, ActionType
        from mjgpt_inference.adapter import PlayerView
        view = PlayerView(1)
        view.state.last_discard_actor = 0
        view.trigger_actor, view.trigger_tile = 0, "5m"
        actions = [
            Action(ActionType.CHI, 20, [12, 17]),
            Action(ActionType.PON, 19, [16, 17]),
            Action(ActionType.DAIMINKAN, 19, [16, 17, 18]),
            Action(ActionType.ANKAN, 16, [16, 17, 18, 19]),
            Action(ActionType.KAKAN, 16), Action(ActionType.RON), Action(ActionType.PASS),
        ]
        obs = SimpleNamespace(drawn_tile=None, legal_actions=lambda: actions)
        typ, candidates = view.candidates(obs)
        self.assertEqual(typ, "REACTION_TO_DISCARD")
        texts = {c.action.text for c in candidates}
        self.assertIn("CHI 4m 5m 6m FROM_KAMI", texts)
        self.assertIn("PON 5m 5m 5mr FROM_KAMI", texts)
        self.assertIn("MINKAN 5m 5m 5m 5mr FROM_KAMI", texts)
        self.assertIn("ANKAN 5m 5m 5m 5mr", texts)
        self.assertIn("KAKAN 5m", texts)
        self.assertIn("RON", texts)

    def test_context_trimming_preserves_actions_and_latest_discards(self):
        from riichienv import RiichiEnv
        from mjgpt_inference.adapter import PlayerView
        from mjgpt_converter.state import RiverDiscard
        from mjgpt_training.tokenizer import build_fixed_vocab, tokenize_text
        env = RiichiEnv(seed=42)
        obs = env.reset()[0]
        view = PlayerView(0)
        view.update(obs)
        typ, candidates = view.candidates(obs)
        for pid in range(4):
            for i in range(30):
                view.state.players[pid].river.append(RiverDiscard("1m", "HAND"))
                view.river_order.append((pid, i))
        vocab = build_fixed_vocab()
        sample, trimmed = view.sample(typ, candidates, vocab, 280)
        self.assertGreater(trimmed, 0)
        self.assertLessEqual(len(tokenize_text(sample.input_text, score_mode=vocab.score_mode())), 280)
        self.assertEqual(sample.input_text.count("</A"), len(candidates))
        self.assertEqual(len(view.state.players[0].river), 30)

    def test_seeded_full_game_and_riichi_followup_are_reproducible(self):
        from mjgpt_inference.policy import BaselineAgent
        from mjgpt_inference.runner import play_game
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def play(name):
                return play_game([BaselineAgent("heuristic") for _ in range(4)], seed=42, mode="east",
                                 game_id=name, output_dir=root)
            a, b = play("first"), play("second")
            self.assertEqual(a["status"], "complete", a.get("error"))
            self.assertEqual(a["scores"], b["scores"])
            self.assertEqual(sorted(a["ranks"]), [1, 2, 3, 4])
            self.assertEqual(read_jsonl(root / "games/first/events.mjai.jsonl"),
                             read_jsonl(root / "games/second/events.mjai.jsonl"))
            decisions = read_jsonl(root / "games/first/decisions.jsonl")
            reaches = [d for d in decisions if d["selected_action"].startswith("RIICHI ")]
            self.assertTrue(reaches)
            self.assertTrue(all(len(d["applied_event_indices"]) == 2 for d in reaches))

    def test_final_and_periodic_checkpoint_loading(self):
        import torch
        from dataclasses import asdict
        from mjgpt_inference.policy import PolicyAgent
        from mjgpt_training.model import MahjongPolicyModel, ModelConfig
        from mjgpt_training.tokenizer import build_fixed_vocab
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = build_fixed_vocab()
            vocab.save(root / "vocab.json")
            config = ModelConfig.preset("debug", vocab_size=len(vocab.id_to_token))
            model = MahjongPolicyModel(config)
            (root / "checkpoints").mkdir()
            for prefix in ("", "checkpoints/step_7_"):
                torch.save(model.state_dict(), root / f"{prefix}model.pt")
                write_json(root / f"{prefix}model_config.json", asdict(config))
            a, b = PolicyAgent(root, device="cpu"), PolicyAgent(root, step=7, device="cpu")
            self.assertFalse(a.model.training)
            for x, y in zip(a.model.parameters(), b.model.parameters()):
                self.assertTrue(torch.equal(x, y))
            from riichienv import RiichiEnv
            from mjgpt_inference.adapter import PlayerView
            obs = RiichiEnv(seed=42).reset()[0]
            view = PlayerView(0)
            view.update(obs)
            typ, candidates = view.candidates(obs)
            first = a.predict(view, obs, candidates, typ)
            second = b.predict(view, obs, candidates, typ)
            self.assertEqual(first.index, second.index)
            self.assertEqual(first.probabilities, second.probabilities)
            self.assertAlmostEqual(sum(first.probabilities), 1, places=6)

    def test_models_with_different_vocabularies_can_share_a_table(self):
        import torch
        from dataclasses import asdict
        from mjgpt_inference.policy import PolicyAgent
        from mjgpt_inference.runner import play_game
        from mjgpt_training.model import MahjongPolicyModel, ModelConfig
        from mjgpt_training.tokenizer import MahjongVocab, build_fixed_vocab
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agents = []
            for index in range(2):
                folder = root / f"policy-{index}"
                folder.mkdir()
                vocab = build_fixed_vocab()
                if index:
                    vocab = MahjongVocab.from_tokens([*vocab.id_to_token, "EXTRA_TOKEN"], tokenization=vocab.tokenization)
                vocab.save(folder / "vocab.json")
                config = ModelConfig.preset("debug", vocab_size=len(vocab.id_to_token))
                torch.save(MahjongPolicyModel(config).state_dict(), folder / "model.pt")
                write_json(folder / "model_config.json", asdict(config))
                agents.append(PolicyAgent(folder, device="cpu"))
            self.assertNotEqual(agents[0].config.vocab_size, agents[1].config.vocab_size)
            result = play_game(agents * 2, seed=42, mode="single", game_id="mixed", output_dir=root)
            self.assertEqual(result["status"], "complete", result.get("error"))


if __name__ == "__main__":
    unittest.main()
