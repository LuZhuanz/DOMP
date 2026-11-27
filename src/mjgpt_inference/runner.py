from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


MODES = {"single": "4p-red-single", "east": "4p-red-east", "hanchan": "4p-red-half"}
EVENT_TYPES = {
    "DISCARD": "dahai", "RIICHI": "reach", "CHI": "chi", "PON": "pon", "MINKAN": "daiminkan",
    "ANKAN": "ankan", "KAKAN": "kakan", "TSUMO": "hora", "RON": "hora", "KYUUSHU_KYUUHAI": "ryukyoku",
}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def play_game_steps(agents, *, seed: int, mode: str, game_id: str, output_dir: Path | None, challenger_seat=None, recorder=None) -> dict:
    from riichienv import ActionType, GameRule, RiichiEnv
    from .adapter import PlayerView
    from .policy import BaselineAgent

    game_dir = output_dir / "games" / game_id if output_dir else None
    if game_dir:
        game_dir.mkdir(parents=True, exist_ok=False)
    env = RiichiEnv(game_mode=MODES[mode], rule=GameRule.default_tenhou(), seed=seed)
    views = [PlayerView(seat) for seat in range(4)]
    for seat, agent in enumerate(agents):
        if isinstance(agent, BaselineAgent):
            agent.reset(seed * 4 + seat)
    decisions: list[dict] = []
    decision_count = 0
    pending: dict[int, tuple[int, dict]] = {}
    start = time.perf_counter()
    result = {"game_id": game_id, "seed": seed, "mode": mode, "agents": [a.name for a in agents],
              "challenger_seat": challenger_seat, "status": "running"}
    try:
        observations = env.reset()
        while not env.done():
            actions, records = {}, {}
            for seat, obs in observations.items():
                views[seat].update(obs)
                if seat in pending:
                    tile, record = pending.pop(seat)
                    action = next(a for a in obs.legal_actions() if a.action_type == ActionType.DISCARD and a.tile == tile)
                    actions[seat] = action
                    records[seat] = (record, "DISCARD")
                    continue
                decision_type, candidates = views[seat].candidates(obs)
                if not candidates:
                    raise RuntimeError(f"seat {seat} has an observation but no candidates")
                prediction = yield (agents[seat], views[seat], obs, candidates, decision_type)
                selected = candidates[prediction.index]
                record = None
                if recorder is not None:
                    recorder.record(env, views[seat], prediction, decision_count)
                if game_dir:
                    record = {
                        "decision_id": decision_count, "event_index": views[seat].event_index,
                        "actor": seat, "decision_type": decision_type, "agent": agents[seat].name,
                        "input_text": prediction.input_text, "trimmed_river_entries": prediction.trimmed_river_entries,
                        "candidates": [{"id": f"A{i}", "kind": c.action.kind, "text": c.action.text,
                                        "probability": prediction.probabilities[i],
                                        "logit": prediction.logits[i] if prediction.logits is not None else None}
                                       for i, c in enumerate(candidates)],
                        "selected_index": prediction.index, "selected_action": selected.action.text,
                        "inference_ms": prediction.elapsed_ms, "applied": False, "applied_event_indices": [],
                    }
                    if prediction.training_data is not None:
                        record["rl"] = prediction.training_data
                    decisions.append(record)
                decision_count += 1
                actions[seat] = selected.engine_action
                records[seat] = (record, selected.action.kind)
                if selected.followup_tile is not None:
                    pending[seat] = (selected.followup_tile, record)
            before = len(env.mjai_log) if game_dir else 0
            observations = env.step(actions)
            if not game_dir:
                continue
            new_events = env.mjai_log[before:]
            for seat, (record, kind) in records.items():
                if kind == "PASS":
                    record["applied"] = True
                    continue
                indices = [before + i for i, e in enumerate(new_events)
                           if e["type"] == EVENT_TYPES[kind] and e.get("actor") == seat]
                record["applied_event_indices"].extend(indices)
                record["applied"] = bool(record["applied_event_indices"])
        result.update(status="complete", scores=list(env.scores()), ranks=[int(r) for r in env.ranks()])
    except GeneratorExit:
        result.update(status="interrupted", error="driver closed before completion")
        raise
    except KeyboardInterrupt:
        result.update(status="interrupted", error="KeyboardInterrupt")
        raise
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    finally:
        events = list(env.mjai_log)
        result.update(elapsed_seconds=time.perf_counter() - start, decisions=decision_count,
                      inference_ms=sum(d["inference_ms"] for d in decisions),
                      trimmed_decisions=sum(d["trimmed_river_entries"] > 0 for d in decisions))
        # Names in the exported log identify the policies rather than anonymous seats.
        for event in events:
            if event["type"] == "start_game":
                event["names"] = [a.name for a in agents]
        if game_dir:
            write_jsonl(game_dir / "events.mjai.jsonl", events)
            write_jsonl(game_dir / "decisions.jsonl", decisions)
            result["rounds"] = round_results(events) if result["status"] == "complete" else []
        if result["status"] == "complete":
            hands = sum(e["type"] == "start_kyoku" for e in events)
            result["seat_statistics"] = []
            for seat in range(4):
                hand = -1
                wins, deal_ins, riichis = set(), set(), set()
                for event in events:
                    if event["type"] == "start_kyoku":
                        hand += 1
                    elif event["type"] == "hora":
                        if event["actor"] == seat:
                            wins.add(hand)
                        if event["target"] == seat and event["actor"] != seat:
                            deal_ins.add(hand)
                    elif event["type"] == "reach_accepted" and event["actor"] == seat:
                        riichis.add(hand)
                result["seat_statistics"].append(dict(hands=hands, wins=len(wins),
                                                       deal_ins=len(deal_ins), riichis=len(riichis)))
        if game_dir:
            write_json(game_dir / "result.json", result)
        if recorder is not None:
            fields = ('bakaze', 'kyoku', 'honba', 'kyotaku', 'scores')
            result['starts'] = [(i, {key: e[key] for key in fields})
                                for i, e in enumerate(events) if e['type'] == 'start_kyoku']
    return result


def play_game(agents, **kwargs) -> dict:
    """Synchronous facade over the shared, batchable environment driver."""
    game = play_game_steps(agents, **kwargs)
    try:
        request = next(game)
        while True:
            agent, view, obs, candidates, decision_type = request
            request = game.send(agent.predict(view, obs, candidates, decision_type))
    except StopIteration as completed:
        return completed.value
    finally:
        game.close()


def round_results(events: list[dict]) -> list[dict]:
    from riichienv.visualizer import GameViewer

    viewer = GameViewer.from_list(events)
    results = []
    for i, summary in enumerate(viewer.summary()):
        wins = viewer.get_results(i)
        results.append({**summary, "wins": [
            {"han": w.han, "fu": w.fu, "yakuman": w.yakuman,
             "yaku": [{"name": y.name, "name_en": y.name_en} for y in w.yaku_list()]}
            for w in wins
        ]})
    return results


def summarize(output_dir: Path) -> dict:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((output_dir / "games").glob("*/result.json"))]
    by_agent = {}
    for result in results:
        if result["status"] != "complete":
            continue
        events = read_jsonl(output_dir / "games" / result["game_id"] / "events.mjai.jsonl")
        hands = sum(e["type"] == "start_kyoku" for e in events)
        for seat, name in enumerate(result["agents"]):
            s = by_agent.setdefault(name, {"games": 0, "hands": 0, "rank_sum": 0, "firsts": 0,
                                           "net_score_sum": 0, "wins": 0, "deal_ins": 0, "riichis": 0})
            s["games"] += 1
            s["hands"] += hands
            s["rank_sum"] += result["ranks"][seat]
            s["firsts"] += result["ranks"][seat] == 1
            s["net_score_sum"] += result["scores"][seat] - 25000
            # Multiple ron counts as one deal-in hand for the discarder.
            hand_id = -1
            wins, deal_ins, riichis = set(), set(), set()
            for event in events:
                if event["type"] == "start_kyoku":
                    hand_id += 1
                elif event["type"] == "hora":
                    if event["actor"] == seat:
                        wins.add(hand_id)
                    if event["target"] == seat and event["actor"] != seat:
                        deal_ins.add(hand_id)
                elif event["type"] == "reach_accepted" and event["actor"] == seat:
                    riichis.add(hand_id)
            s["wins"] += len(wins)
            s["deal_ins"] += len(deal_ins)
            s["riichis"] += len(riichis)
    for s in by_agent.values():
        s.update(average_rank=s["rank_sum"] / s["games"], first_rate=s["firsts"] / s["games"],
                 average_net_score=s["net_score_sum"] / s["games"],
                 win_rate=s["wins"] / s["hands"], deal_in_rate=s["deal_ins"] / s["hands"],
                 riichi_rate=s["riichis"] / s["hands"])
    summary = {"complete_games": sum(r["status"] == "complete" for r in results),
               "failed_games": sum(r["status"] != "complete" for r in results), "agents": by_agent,
               "elapsed_seconds": sum(r["elapsed_seconds"] for r in results),
               "decisions": sum(r["decisions"] for r in results), "games": results}
    write_json(output_dir / "summary.json", summary)
    return summary


def run_matches(*, model, opponent, output_dir: Path, mode: str, seed: int, games: int, compare: bool) -> dict:
    from .policy import BaselineAgent

    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "run.json").exists():
        raise FileExistsError(f"run already exists: {output_dir}; use a new output directory")
    write_json(output_dir / "run.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "format_version": 1,
        "model": {"name": model.name, **model.metadata},
        "opponent": {"name": opponent.name, **opponent.metadata} if compare else None,
        "mode": mode, "seed": seed, "seed_count" if compare else "games": games,
        "seat_rotations": 4 if compare else 1, "rule": "tenhou", "action_selection": "argmax",
    })
    from .report import render_run

    try:
        for i in range(games):
            for seat in range(4) if compare else [None]:
                # Keep independent random states for the three baseline seats.
                agents = [BaselineAgent(opponent.name) if isinstance(opponent, BaselineAgent) else opponent for _ in range(4)] if compare else [model] * 4
                if compare:
                    agents[seat] = model
                game_id = f"seed-{seed + i}-seat-{seat if seat is not None else 'all'}"
                result = play_game(agents, seed=seed + i, mode=mode, game_id=game_id,
                                   output_dir=output_dir, challenger_seat=seat)
                print(f"{game_id}: {result['status']} scores={result.get('scores')} "
                      f"seconds={result['elapsed_seconds']:.1f}", flush=True)
                if result["status"] != "complete":
                    print(result["error"], flush=True)
                render_run(output_dir)
    finally:
        summary = summarize(output_dir)
        render_run(output_dir)
    return summary
