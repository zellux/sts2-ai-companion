"""Evaluate the 7E/7F teachers or a terminal-10m checkpoint on locked full-run seeds."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from combat import Combat

from ..protocol import CONTRACTS_DIR
from ..stage6.protocol import STAGE6_SEEDS_PATH
from . import checkpoint, ancient_inputs
from .evaluate_boss import CaptureBossEnv
from .learning import Teachers, policy_episode, policy_episodes
from .model import RunTransformer
from .observation import RunEncoder


def load_split(name: str) -> tuple[list[str], int | None]:
    stage6 = json.loads(STAGE6_SEEDS_PATH.read_text(encoding="utf-8"))
    if name != "milestone":
        return stage6[name], None
    milestone_path = CONTRACTS_DIR / "terminal_10m_a0_milestone.json"
    milestone = json.loads(milestone_path.read_text(encoding="utf-8"))
    prefix = milestone["seed_prefix"]
    seeds = [f"{prefix}{i}" for i in range(milestone["seed_count"])]
    return seeds, milestone["min_victories"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--teacher", action="store_true")
    policy.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test", "milestone"), default="dev")
    parser.add_argument("--workers", type=int, default=1, help="simulator workers for the student")
    parser.add_argument("--device", default="cuda", help="device for the student checkpoint")
    parser.add_argument("--p0", action="store_true", help="use P0 inputs for legacy checkpoints")
    parser.add_argument("--sample", action="store_true", help="sample from the student instead of taking argmax")
    parser.add_argument("--seed", type=int, default=1, help="student sampling RNG seed")
    parser.add_argument("--max-steps", type=int, default=2500)
    args = parser.parse_args()
    if args.workers < 1 or (args.teacher and args.workers != 1):
        parser.error("--workers must be positive and greater than one only for a student checkpoint")
    if args.teacher and args.p0:
        parser.error("--p0 requires --checkpoint")
    if args.teacher and args.sample:
        parser.error("--sample requires a student checkpoint")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    settings = {} if args.teacher else torch.load(
        args.checkpoint, map_location="meta", weights_only=True
    )["settings"]
    f6 = settings.get("relic_display", False)
    version = settings.get("input_version", 1)
    guard = None
    if version in (4, 5, 6):
        from .f7 import configure, preflight
        engine, digest = preflight()
        if digest != settings["vocabulary_sha256"]:
            raise ValueError("input registry mismatch")
        guard = configure(engine, args.checkpoint.parent)
    if version == 6:
        if args.p0 or settings.get("p0") or not f6:
            raise ValueError("v6 requires the F6 backbone")
        encoder = ancient_inputs.AncientEncoder(guard=guard)
    else:
        encoder = RunEncoder(p0=args.p0 or settings.get("p0", False), f6=f6,
                             event_offers=version >= 3, v4=version == 4, v5=version == 5, guard=guard)
    device = torch.device("cpu" if args.teacher else args.device)
    config: dict = {"policy": "7e+7f" if args.teacher else "terminal-10m",
                    "device": str(device), "max_steps": args.max_steps}
    if not args.teacher:
        model = RunTransformer(encoder).to(device)
        checkpoint.load_weights(args.checkpoint, model)
        with args.checkpoint.open("rb") as handle:
            config["checkpoint_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        config.update(swap_potions=encoder.v5, p0=encoder.p0, f6=f6, checkpoint=str(args.checkpoint), sample=args.sample, seed=args.seed, workers=args.workers)

    seeds, milestone_wins = load_split(args.split)
    start = perf_counter()
    with ExitStack() as stack:
        arrivals = {}
        envs = [CaptureBossEnv(stack.enter_context(Combat()), args.max_steps, arrivals)
                for _ in range(args.workers)]
        if args.teacher:
            teachers = Teachers()
            rows = [teachers.play(envs[0], encoder, seed).summary() for seed in seeds]
        elif args.workers == 1:
            rows = [policy_episode(envs[0], encoder, seed, model, device, greedy=not args.sample).summary()
                    for seed in seeds]
        else:
            rows = [episode.summary() for episode in
                    policy_episodes(envs, encoder, seeds, model, device, greedy=not args.sample)]
    wins = sum(row["phase"] == "victory" for row in rows)
    report = {
        "split": "terminal_10m_a0_milestone" if args.split == "milestone" else f"stage6_{args.split}",
        "config": config,
        "runs": len(rows),
        "act1_clears": sum(row["act_index"] >= 1 or row["phase"] == "victory" for row in rows),
        "act2_clears": sum(row["act_index"] >= 2 or row["phase"] == "victory" for row in rows),
        "act3_boss_arrivals": len(arrivals),
        "wins_after_arrival": sum(row["phase"] == "victory" and row["seed"] in arrivals for row in rows),
        "wins": wins,
        "losses": sum(row["phase"] == "game_over" for row in rows),
        "truncations": sum(row["truncation"] is not None for row in rows),
        "elapsed_s": perf_counter() - start,
        "episodes": rows,
    }
    if milestone_wins is not None:
        report["milestone"] = {"minimum_wins": milestone_wins, "passed": wins >= milestone_wins}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{config['policy']}: {report['act1_clears']}/{len(rows)} Act 1, "
          f"{report['act2_clears']}/{len(rows)} Act 2, {wins}/{len(rows)} Victory, "
          f"{report['truncations']} truncations")


if __name__ == "__main__":
    main()
