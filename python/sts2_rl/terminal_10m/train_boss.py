"""Bounded terminal-reward PPO from verified Act 3 training entries."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import random
from pathlib import Path
from time import perf_counter

import torch

from combat import Combat

from . import checkpoint
from .env import TrainingSeeds
from .evaluate_boss import BossEntry, RestoreBossEnv, recover_entries, sha256
from .learning import TrainingBatch, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder
from .train import vram


def load_pool(directory: Path, expected_hash: str) -> tuple[dict[str, BossEntry], int, int]:
    """Validate disjoint, contiguous training shards before using any saved prefix."""
    split = TrainingSeeds()
    entries = {}
    cursor = limit = None
    for path in sorted(directory.glob("[0-9]*.json"), key=lambda p: int(p.stem)):
        shard = json.loads(path.read_text())
        meta = shard["summary"]
        start = meta["start"]
        if start != int(path.stem) or (cursor is not None and start != cursor):
            raise ValueError("training shards must be contiguous and disjoint")
        if meta["checkpoint_sha256"] != expected_hash or limit not in (None, meta["max_steps"]):
            raise ValueError("inconsistent collection checkpoint or step limit")
        cursor = start + meta["runs"]
        limit = meta["max_steps"]
        seeds = [split.at(i) for i in range(start, cursor)]
        if [row["seed"] for row in shard["episodes"]] != seeds:
            raise ValueError("shard must contain consecutive training seeds")
        if len(shard["entries"]) != meta["entries"] or not set(shard["entries"]).issubset(seeds):
            raise ValueError("invalid training entries")
        for seed, entry in shard["entries"].items():
            entries[seed] = BossEntry(tuple(entry["prefix"]), entry["state"])
    if not entries:
        raise ValueError("empty Boss training pool")
    return entries, limit, cursor


def partition(seeds: list[str], rounds: int, rng_seed: int) -> list[list[str]]:
    if len(seeds) < rounds:
        raise ValueError("each update needs at least one entry")
    shuffled = seeds.copy()
    random.Random(rng_seed).shuffle(shuffled)
    return [shuffled[i::rounds] for i in range(rounds)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source-report", type=Path)
    source_group.add_argument("--pool-dir", type=Path, help="partition training shards across updates")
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
    start = perf_counter()
    collection_hash = sha256(args.collection_checkpoint)
    if args.pool_dir:
        entries, limit, reserved = load_pool(args.pool_dir, collection_hash)
        groups = partition(list(entries), args.updates, args.seed)
    else:
        source = json.loads(args.source_report.read_text())
        entries = recover_entries(source, args.collection_checkpoint, encoder, device)
        limit = source["config"]["max_steps"]
        reserved = source["start_ppo_seed_offset"] + len(source["ppo"][0]["episodes"])
        groups = [list(entries)] * args.updates
    report = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source_sha256": sha256(args.source_report) if args.source_report else None,
        "collection_sha256": collection_hash,
        "initial_sha256": sha256(args.checkpoint),
        "torch": torch.__version__,
        "entries": len(entries),
        "recovery_s": perf_counter() - start,
        "batches": [],
    }
    model = RunTransformer(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    cursor, updates, settings = checkpoint.load(args.checkpoint, model, optimizer, device)
    if settings["max_steps"] != limit:
        raise ValueError("full-run step limits must match")
    # Reserve the entire source cohort before any future full-run training.
    cursor = max(cursor, reserved)
    report["next_seed"] = cursor
    report["batch_size"] = settings["batch_size"]
    report["epochs"] = settings["ppo_epochs"]
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    torch.manual_seed(args.seed)
    verified = 0
    path = args.out_dir / "checkpoint.pt"
    with ExitStack() as stack:
        envs = [RestoreBossEnv(stack.enter_context(Combat()), limit, entries)
                for _ in range(min(args.workers, len(entries)))]
        for i, group in enumerate(groups):
            seeds = group * args.repeats
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            episodes = policy_episodes(envs, encoder, seeds, model, device)
            elapsed = perf_counter() - start
            verified += len(seeds)
            if sum(env.verified_entries for env in envs) != verified:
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
