from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MJGPT 推理、自我对局与离线回放")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("selfplay", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--step", type=int)
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        p.add_argument("--mode", choices=("single", "east", "hanchan"), default="hanchan")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
        if name == "selfplay":
            p.add_argument("--games", type=int, default=1)
        else:
            p.add_argument("--opponent", default="heuristic", help="random, heuristic, or another training directory")
            p.add_argument("--opponent-step", type=int)
            p.add_argument("--seed-count", type=int, default=10)
    render = sub.add_parser("render")
    render.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "render":
        from .report import render_run

        print(render_run(args.run_dir, force=True))
        return 0
    import torch
    from .policy import BaselineAgent, PolicyAgent
    from .runner import run_matches

    count = args.games if args.command == "selfplay" else args.seed_count
    if count < 1 or args.threads < 1:
        parser.error("game/seed count and threads must be positive")
    torch.set_num_threads(args.threads)
    model = PolicyAgent(args.run_dir, step=args.step, device=args.device)
    opponent = None
    if args.command == "compare":
        opponent = BaselineAgent(args.opponent) if args.opponent in ("random", "heuristic") else PolicyAgent(
            Path(args.opponent), step=args.opponent_step, device=args.device,
        )
    summary = run_matches(model=model, opponent=opponent, output_dir=args.output_dir, mode=args.mode,
                          seed=args.seed, games=count, compare=args.command == "compare")
    print(f"report: {args.output_dir / 'index.html'}", flush=True)
    if summary["failed_games"]:
        raise SystemExit(1)
    return 0
