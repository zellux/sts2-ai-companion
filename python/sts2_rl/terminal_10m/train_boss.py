"""Bounded terminal-reward PPO from verified Act 3 training entries."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from combat import Combat

from . import checkpoint
from .evaluate_boss import RestoreBossEnv, recover_entries, sha256
from .learning import TrainingBatch, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder
from .train import vram


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", required=True, type=Path)
    parser.add_argument("--collection-checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=4096)
    args = parser.parse_args()
    if min(args.workers, args.updates, args.repeats) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("workers, updates, repeats and learning rate must be positive and finite")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    encoder = RunEncoder()
    source = json.loads(args.source_report.read_text())
    start = perf_counter()
    entries = recover_entries(source, args.collection_checkpoint, encoder, device)
    report = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source_sha256": sha256(args.source_report),
        "collection_sha256": sha256(args.collection_checkpoint),
        "initial_sha256": sha256(args.checkpoint),
        "torch": torch.__version__,
        "entries": len(entries),
        "recovery_s": perf_counter() - start,
        "batches": [],
    }
    model = RunTransformer(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    cursor, updates, settings = checkpoint.load(args.checkpoint, model, optimizer, device)
    limit = source["config"]["max_steps"]
    if settings["max_steps"] != limit:
        raise ValueError("full-run step limits must match")
    # Reserve the entire source cohort before any future full-run training.
    cursor = max(cursor, source["start_ppo_seed_offset"] + len(source["ppo"][0]["episodes"]))
    report["next_seed"] = cursor
    report["batch_size"] = settings["batch_size"]
    report["epochs"] = settings["ppo_epochs"]
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    torch.manual_seed(args.seed)
    seeds = list(entries) * args.repeats
    path = args.out_dir / "checkpoint.pt"
    with ExitStack() as stack:
        envs = [RestoreBossEnv(stack.enter_context(Combat()), limit, entries)
                for _ in range(min(args.workers, len(seeds)))]
        for i in range(args.updates):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            episodes = policy_episodes(envs, encoder, seeds, model, device)
            elapsed = perf_counter() - start
            if sum(env.verified_entries for env in envs) != (i + 1) * len(seeds):
                raise RuntimeError("incomplete Boss entry verification")
            data = TrainingBatch.build(episodes, ppo=True)
            start = perf_counter()
            metrics = update(model, optimizer, data, device, batch_size=settings["batch_size"],
                             epochs=settings["ppo_epochs"], ppo=True)
            row = {
                "attempts": len(episodes),
                "wins": sum(e.end.state["phase"] == "victory" for e in episodes),
                "truncations": sum(e.end.truncation is not None for e in episodes),
                "rollout_s": elapsed,
                "update_s": perf_counter() - start,
                **metrics, **vram(device),
            }
            report["batches"].append(row)
            updates += 1
            checkpoint.save(path, model, optimizer, device, next_seed=cursor, updates=updates, settings=settings)
            report["checkpoint_sha256"] = sha256(path)
            (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"Update {i + 1} {row}", flush=True)


if __name__ == "__main__":
    main()
