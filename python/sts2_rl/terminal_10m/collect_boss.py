"""Collect disjoint full training runs in bounded shards for Boss PPO."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter


def collect(args: argparse.Namespace, index: int) -> dict:
    import torch
    from contextlib import ExitStack

    from combat import Combat
    from . import checkpoint
    from .env import TrainingSeeds
    from .evaluate_boss import CaptureBossEnv, sha256
    from .learning import policy_episodes
    from .model import RunTransformer
    from .observation import RunEncoder

    torch.set_num_threads(1)
    split = TrainingSeeds()
    start = args.start + index * args.size
    seeds = [split.at(start + i) for i in range(args.size)]
    path = args.out_dir / f"{start}.json"
    if path.exists():
        raise FileExistsError(path)
    device = torch.device("cuda")
    encoder = RunEncoder()
    model = RunTransformer(encoder).to(device)
    checkpoint.load_weights(args.checkpoint, model)
    torch.manual_seed(args.seed + start)
    captured = {}
    begin = perf_counter()
    with ExitStack() as stack:
        envs = [CaptureBossEnv(stack.enter_context(Combat()), args.max_steps, captured)
                for _ in range(args.workers)]
        episodes = policy_episodes(envs, encoder, seeds, model, device)
    entries = {}
    for episode in episodes:
        if episode.seed in captured:
            steps, state = captured[episode.seed]
            entries[episode.seed] = {"prefix": [c.action for c in episode.choices[:steps]], "state": state}
    summary = {
        "start": start, "runs": len(episodes), "workers": args.workers,
        "rng": args.seed + start, "max_steps": args.max_steps,
        "decisions": sum(len(e.choices) for e in episodes),
        "entries": len(entries), "wins": sum(e.end.state["phase"] == "victory" for e in episodes),
        "truncations": sum(e.end.truncation is not None for e in episodes),
        "elapsed_s": perf_counter() - begin,
        "checkpoint_sha256": sha256(args.checkpoint),
    }
    with path.open("x") as handle:
        json.dump({"summary": summary, "episodes": [e.summary() for e in episodes], "entries": entries}, handle)
    print(start, summary["entries"], summary["wins"], round(summary["elapsed_s"], 2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--processes", type=int, required=True)
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=9000)
    args = parser.parse_args()
    if min(args.shards, args.processes, args.size, args.workers, args.max_steps) < 1 or args.start < 0:
        parser.error("positive sizes and a nonnegative training offset required")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    begin = perf_counter()
    with ProcessPoolExecutor(args.processes, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(collect, [args] * args.shards, range(args.shards)))
    elapsed = perf_counter() - begin
    report = {"processes": args.processes, "wall_s": elapsed,
              "decisions_per_s": sum(r["decisions"] for r in rows) / elapsed,
              "runs_per_s": sum(r["runs"] for r in rows) / elapsed, "shards": rows}
    (args.out_dir / f"batch-{args.start}.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "shards"}, flush=True)


if __name__ == "__main__":
    main()
