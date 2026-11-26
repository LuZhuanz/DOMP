from __future__ import annotations

import copy
import json
from dataclasses import dataclass

from riichienv import ActionType, HandEvaluator

from mjgpt_converter.actions import LegalAction
from mjgpt_converter.encoder import encode_state
from mjgpt_converter.state import GameState, Meld, RiverDiscard
from mjgpt_converter.tiles import from_rel, index_tile, normalize_tile, sort_tiles, tile_base
from mjgpt_training.samples import PolicySample
from mjgpt_training.tokenizer import tokenize_text


ORDER = {name: i for i, name in enumerate([
    "PASS", "TSUMO", "RON", "KYUUSHU_KYUUHAI", "ANKAN", "KAKAN", "MINKAN",
    "RIICHI", "DISCARD", "CHI", "PON",
])}


def tile_text(tile: int) -> str:
    text = index_tile(tile // 4)
    return text + "r" if tile in (16, 52, 88) else text


@dataclass
class Candidate:
    action: LegalAction
    engine_action: object
    followup_tile: int | None = None


class PlayerView:
    """Only this seat's observation enters the policy encoder."""

    def __init__(self, seat: int):
        self.seat = seat
        self.state = GameState()
        self.trigger_actor: int | None = None
        self.trigger_tile: str | None = None
        self.river_order: list[tuple[int, int]] = []

    def update(self, obs) -> None:
        for raw in obs.new_events():
            self.apply_event(json.loads(raw) if isinstance(raw, str) else raw)
        state = self.state
        state.scores = list(obs.scores)
        for pid, riichi in enumerate(obs.riichi_declared):
            state.players[pid].riichi = riichi
        own = list(obs.hand)
        drawn = obs.drawn_tile
        if drawn is not None:
            own.remove(drawn)
        player = state.players[self.seat]
        player.hand = sort_tiles([tile_text(t) for t in own])
        player.draw = tile_text(drawn) if drawn is not None else None

    def apply_event(self, event: dict) -> None:
        state = self.state
        typ = event["type"]
        if typ == "start_game":
            state.start_game(event, "selfplay")
        elif typ == "start_kyoku":
            visible = dict(event, tehais=[[] for _ in range(4)])
            state.start_kyoku(visible)
            self.river_order = []
            self.trigger_actor = self.trigger_tile = None
        elif typ == "tsumo":
            state.wall_left = max(0, state.wall_left - 1)
        elif typ == "dahai":
            pid = event["actor"]
            player = state.players[pid]
            riichi_decl = player.pending_reach
            post = player.riichi and not riichi_decl
            player.river.append(RiverDiscard(
                normalize_tile(event["pai"]), "TSUMOGIRI" if event["tsumogiri"] else "HAND",
                riichi_decl=riichi_decl, post_riichi=post,
            ))
            self.river_order.append((pid, len(player.river) - 1))
            if post:
                player.ippatsu = False
            self.trigger_actor = state.last_discard_actor = pid
            self.trigger_tile = state.last_discard_tile = normalize_tile(event["pai"])
        elif typ == "reach":
            state.on_reach(event["actor"])
        elif typ == "reach_accepted":
            state.on_reach_accepted(event["actor"])
        elif typ == "dora":
            state.add_dora(event["dora_marker"])
        elif typ in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            pid = event["actor"]
            player = state.players[pid]
            consumed = [normalize_tile(t) for t in event.get("consumed", []) if t != "?"]
            tile = normalize_tile(event.get("pai", consumed[0] if consumed else "?"))
            if typ == "kakan":
                meld = next(m for m in player.melds if m.kind == "PON" and tile_base(m.tiles[0]) == tile_base(tile))
                meld.kind = "KAKAN"
                meld.tiles = sort_tiles(meld.tiles + [tile])
            else:
                kind = {"chi": "CHI", "pon": "PON", "daiminkan": "MINKAN", "ankan": "ANKAN"}[typ]
                target = event.get("target")
                tiles = consumed if typ == "ankan" else consumed + [tile]
                player.melds.append(Meld(kind, sort_tiles(tiles), target, typ != "ankan"))
                if target is not None:
                    state.mark_called(pid, target)
            state.any_call = True
            state.clear_ippatsu_on_call()
            if typ in ("kakan", "ankan"):
                self.trigger_actor, self.trigger_tile = pid, tile
        elif typ in ("hora", "ryukyoku") and "scores" in event:
            state.scores = list(event["scores"])

    def candidates(self, obs) -> tuple[str, list[Candidate]]:
        legal = obs.legal_actions()
        own_turn = any(a.action_type == ActionType.DISCARD for a in legal)
        decision_type = (
            "SELF_TURN_AFTER_DRAW" if obs.drawn_tile is not None else "SELF_TURN_AFTER_MELD"
        ) if own_turn else "REACTION_TO_DISCARD"
        candidates: list[Candidate] = []
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]

        def discard_text(action) -> str:
            source = "TSUMOGIRI" if action.tile == obs.drawn_tile and not obs.forced_tedashi else "HAND"
            return f"DISCARD {tile_text(action.tile)} {source}"

        for action in legal:
            typ = action.action_type
            followup = None
            if typ == ActionType.DISCARD:
                kind, text = "DISCARD", discard_text(action)
            elif typ == ActionType.RIICHI:
                for discard in discards:
                    tiles = list(obs.hand)
                    tiles.remove(discard.tile)
                    if HandEvaluator(tiles, list(obs.melds[self.seat])).is_tenpai():
                        candidates.append(Candidate(LegalAction("RIICHI", "RIICHI " + discard_text(discard)), action, discard.tile))
                continue
            elif typ in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
                kind = {ActionType.CHI: "CHI", ActionType.PON: "PON", ActionType.DAIMINKAN: "MINKAN"}[typ]
                tiles = sort_tiles([tile_text(t) for t in [*action.consume_tiles, action.tile]])
                text = f"{kind} {' '.join(tiles)} {from_rel(self.state.last_discard_actor, self.seat)}"
            elif typ == ActionType.ANKAN:
                kind = "ANKAN"
                text = "ANKAN " + " ".join(sort_tiles([tile_text(t) for t in action.consume_tiles]))
            elif typ == ActionType.KAKAN:
                kind, text = "KAKAN", f"KAKAN {tile_base(tile_text(action.tile))}"
            else:
                kind = {
                    ActionType.PASS: "PASS", ActionType.TSUMO: "TSUMO", ActionType.RON: "RON",
                    ActionType.KYUSHU_KYUHAI: "KYUUSHU_KYUUHAI",
                }[typ]
                text = kind
            candidates.append(Candidate(LegalAction(kind, text), action, followup))
        # Physical copies of the same non-red tile share one text candidate.
        unique: dict[str, Candidate] = {}
        for candidate in sorted(candidates, key=lambda c: (ORDER[c.action.kind], c.action.text)):
            unique.setdefault(candidate.action.text, candidate)
        return decision_type, list(unique.values())

    def sample(self, decision_type: str, candidates: list[Candidate], vocab, max_length: int):
        state = self.state
        removed = 0
        cursor = 0
        while True:
            text, _ = encode_state(
                state, self.seat, decision_type, [c.action for c in candidates], "A0", "",
                trigger_actor=self.trigger_actor if decision_type == "REACTION_TO_DISCARD" else None,
                trigger_tile=self.trigger_tile if decision_type == "REACTION_TO_DISCARD" else None,
            )
            text = text.split("<CHOICE>", 1)[0].rstrip() + "\n<CHOICE>"
            if len(tokenize_text(text, score_mode=vocab.score_mode())) <= max_length:
                return PolicySample(text, 0, len(candidates), decision_type), removed
            if cursor == 0:
                state = copy.deepcopy(state)
            if cursor >= len(self.river_order):
                raise ValueError("state and legal actions exceed checkpoint context length")
            pid, _ = self.river_order[cursor]
            # Never remove a player's most recent discard (including its call/riichi flags).
            if len(state.players[pid].river) > 1:
                state.players[pid].river.pop(0)
                removed += 1
            cursor += 1
