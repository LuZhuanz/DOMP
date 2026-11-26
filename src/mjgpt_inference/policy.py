from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from riichienv import calculate_shanten

from mjgpt_training.collator import PolicyCollator
from mjgpt_training.model import MahjongPolicyModel, ModelConfig
from mjgpt_training.tokenizer import MahjongVocab, encode_sample

from .adapter import Candidate, PlayerView


from .prediction import Prediction


class PolicyAgent:
    def __init__(self, run_dir: Path, *, step: int | None = None, device: str = "auto"):
        prefix = run_dir / "checkpoints" / f"step_{step}_" if step is not None else run_dir / ""
        model_path = Path(str(prefix) + "model.pt") if step is not None else run_dir / "model.pt"
        config_path = Path(str(prefix) + "model_config.json") if step is not None else run_dir / "model_config.json"
        self.vocab = MahjongVocab.load(run_dir / "vocab.json")
        self.config = ModelConfig(**json.loads(config_path.read_text()))
        if len(self.vocab.id_to_token) != self.config.vocab_size:
            raise ValueError("checkpoint config and vocab size differ")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.model = MahjongPolicyModel(self.config).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.model.eval()
        self.collator = PolicyCollator(pad_id=self.vocab.pad_id, max_length=self.config.max_position_embeddings)
        self.name = f"{run_dir.name}@{step if step is not None else 'final'}"
        self.metadata = {"kind": "model", "run_dir": str(run_dir.resolve()), "step": step, "device": str(self.device)}

    @torch.inference_mode()
    def predict(self, view: PlayerView, obs, candidates: list[Candidate], decision_type: str) -> Prediction:
        start = time.perf_counter()
        sample, trimmed = view.sample(decision_type, candidates, self.vocab, self.config.max_position_embeddings)
        batch = self.collator([encode_sample(sample, self.vocab)])
        inputs = {name: getattr(batch, name).to(self.device) for name in (
            "input_ids", "attention_mask", "choice_positions", "action_positions", "action_mask",
        )}
        logits = self.model(**inputs).logits[0].float()
        probabilities = logits.softmax(-1).cpu().tolist()
        return Prediction(
            int(logits.argmax()), probabilities, logits.cpu().tolist(), sample.input_text, trimmed,
            (time.perf_counter() - start) * 1000,
        )


class BaselineAgent:
    def __init__(self, kind: str):
        self.name = kind
        self.metadata = {"kind": kind}
        self.rng = random.Random(0)

    def reset(self, seed: int):
        self.rng.seed(seed)

    def predict(self, view: PlayerView, obs, candidates: list[Candidate], decision_type: str) -> Prediction:
        start = time.perf_counter()
        if self.name == "random":
            index = self.rng.randrange(len(candidates))
            probs = [1 / len(candidates)] * len(candidates)
        else:
            index = self._heuristic(view, obs, candidates)
            probs = [float(i == index) for i in range(len(candidates))]
        return Prediction(index, probs, elapsed_ms=(time.perf_counter() - start) * 1000)

    @staticmethod
    def _heuristic(view, obs, candidates):
        for kind in ("TSUMO", "RON"):
            for i, candidate in enumerate(candidates):
                if candidate.action.kind == kind:
                    return i
        discards = [(i, c) for i, c in enumerate(candidates) if c.action.kind in ("RIICHI", "DISCARD")]
        if not discards:
            return next(i for i, c in enumerate(candidates) if c.action.kind == "PASS")
        # This baseline stays closed, so shanten does not need open-meld handling.
        riichi = [(i, c) for i, c in discards if c.action.kind == "RIICHI"]
        choices = riichi or discards
        visible = [0] * 34
        for tile in obs.hand:
            visible[tile // 4] += 1
        # Called tiles belong to the meld rather than the river; do not count twice.
        from mjgpt_converter.tiles import tile_index
        for player in view.state.players:
            for discard in player.river:
                if discard.called_by is None:
                    visible[tile_index(discard.tile)] += 1
            for meld in player.melds:
                for tile in meld.tiles:
                    visible[tile_index(tile)] += 1
        for tile in view.state.dora_markers:
            visible[tile_index(tile)] += 1

        def quality(item):
            i, candidate = item
            tiles = list(obs.hand)
            tiles.remove(candidate.followup_tile if candidate.followup_tile is not None else candidate.engine_action.tile)
            shanten = calculate_shanten(tiles)
            ukeire = 0
            for base in range(34):
                remaining = 4 - visible[base]
                if remaining > 0 and calculate_shanten(tiles + [base * 4]) < shanten:
                    ukeire += remaining
            return shanten, -ukeire, i

        return min(choices, key=quality)[0]
