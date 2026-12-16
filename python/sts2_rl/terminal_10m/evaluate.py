"""Evaluate the 7E/7F teachers or a terminal-10m checkpoint on locked dev seeds."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from combat import Combat

from ..stage6.protocol import STAGE6_SEEDS_PATH
from .env import FullRunEnv
from .learning import Teachers, policy_episode
from .model import RunTransformer
from .observation import RunEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--teacher", action="store_true")
    policy.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="device for the student checkpoint")
    parser.add_argument("--sample", action="store_true", help="sample from the student instead of taking argmax")
    parser.add_argument("--seed", type=int, default=1, help="student sampling RNG seed")
    parser.add_argument("--max-steps", type=int, default=2500)
    args = parser.parse_args()
    if args.teacher and args.sample:
        parser.error("--sample requires a student checkpoint")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    encoder = RunEncoder()
    device = torch.device("cpu" if args.teacher else args.device)
    config: dict = {"policy": "7e+7f" if args.teacher else "terminal-10m",
                    "device": str(device), "max_steps": args.max_steps}
    if args.teacher:
        play = Teachers().play
    else:
        model = RunTransformer(encoder).to(device)
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if payload["format_version"] != 1:
            raise ValueError("unsupported checkpoint format")
        model.load_state_dict(payload["model"])
        del payload
        with args.checkpoint.open("rb") as handle:
            config["checkpoint_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        config.update(checkpoint=str(args.checkpoint), sample=args.sample, seed=args.seed)
        play = partial(policy_episode, model=model, device=device, greedy=not args.sample)

    seeds = json.loads(STAGE6_SEEDS_PATH.read_text(encoding="utf-8"))["dev"]
    start = perf_counter()
    rows = []
    with Combat() as engine:
        env = FullRunEnv(engine, max_steps=args.max_steps)
        for seed in seeds:
            rows.append(play(env, encoder, seed).summary())
    wins = sum(row["phase"] == "victory" for row in rows)
    report = {
        "split": "stage6_dev",
        "config": config,
        "runs": len(rows),
        "act1_clears": sum(row["act_index"] >= 1 or row["phase"] == "victory" for row in rows),
        "act2_clears": sum(row["act_index"] >= 2 or row["phase"] == "victory" for row in rows),
        "wins": wins,
        "losses": sum(row["phase"] == "game_over" for row in rows),
        "truncations": sum(row["truncation"] is not None for row in rows),
        "elapsed_s": perf_counter() - start,
        "episodes": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{config['policy']}: {report['act1_clears']}/{len(rows)} Act 1, "
          f"{report['act2_clears']}/{len(rows)} Act 2, {wins}/{len(rows)} Victory, "
          f"{report['truncations']} truncations")


if __name__ == "__main__":
    main()
