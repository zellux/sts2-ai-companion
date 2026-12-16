"""Compare greedy and sampled actions from identical Act 3 Boss entries."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from combat import Combat

from . import checkpoint
from .env import FullRunEnv, TrainingSeeds, Transition
from .learning import Episode, policy_episodes
from .model import RunTransformer
from .observation import RunEncoder


@dataclass(frozen=True)
class BossEntry:
    prefix: tuple[int, ...]
    state: dict[str, Any]


def is_act3_boss(state: dict[str, Any]) -> bool:
    return state["act_index"] == 2 and state["phase"] == "combat" and state["combat"]["room"] == "Boss"


class CaptureBossEnv(FullRunEnv):
    def __init__(self, engine: Combat, max_steps: int, captured: dict):
        super().__init__(engine, max_steps)
        self.captured = captured
        self.seed = ""

    def reset(self, seed: str) -> Transition:
        self.seed = seed
        return super().reset(seed)

    def step(self, action: int) -> Transition:
        result = super().step(action)
        if not result.done and is_act3_boss(result.state) and self.seed not in self.captured:
            self.captured[self.seed] = (self.steps, result.state)
        return result


class RestoreBossEnv(FullRunEnv):
    def __init__(self, engine: Combat, max_steps: int, entries: dict[str, BossEntry]):
        super().__init__(engine, max_steps)
        self.entries = entries
        self.verified_entries = 0

    def reset(self, seed: str) -> Transition:
        entry = self.entries[seed]
        result = super().reset(seed)
        for action in entry.prefix:
            result = super().step(action)
        if result.done or not is_act3_boss(result.state) or result.state != entry.state:
            raise RuntimeError(f"Boss entry replay does not match the recorded snapshot for {seed}")
        self.verified_entries += 1
        return result


def recover_entries(
    source: dict,
    collection_path: Path,
    encoder: RunEncoder,
    device: torch.device,
) -> dict[str, BossEntry]:
    if len(source["ppo"]) != 1:
        raise ValueError("the source report must contain exactly one PPO rollout batch")
    expected = source["ppo"][0]["episodes"]
    split = TrainingSeeds()
    seed_offset = source["start_ppo_seed_offset"]
    seeds = [split.at(seed_offset + i) for i in range(len(expected))]
    if seeds != [row["seed"] for row in expected]:
        raise ValueError("the source report must use consecutive training seeds")

    model = RunTransformer(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    offset, updates, _ = checkpoint.load(collection_path, model, optimizer, device)
    if offset != seed_offset or updates != source["start_update"]:
        raise ValueError("the collection checkpoint does not match the source report")

    config = source["config"]
    workers = min(config.get("rollout_workers", 1), len(seeds))
    captured: dict[str, tuple[int, dict]] = {}
    entries = {}
    with ExitStack() as stack:
        envs = [CaptureBossEnv(stack.enter_context(Combat()), config["max_steps"], captured)
                for _ in range(workers)]
        episodes = policy_episodes(envs, encoder, seeds, model, device)
        for episode, original in zip(episodes, expected, strict=True):
            if episode.summary() != original:
                raise RuntimeError(f"original rollout did not reproduce for {episode.seed}")
            if episode.seed in captured:
                steps, state = captured[episode.seed]
                prefix = tuple(choice.action for choice in episode.choices[:steps])
                entries[episode.seed] = BossEntry(prefix, state)
    if not entries:
        raise RuntimeError("the original cohort reached no Act 3 Bosses")
    print(f"Reproduced {len(seeds)} original runs and recovered {len(entries)} Boss entries", flush=True)
    return entries


def outcome(episode: Episode) -> dict:
    return {
        "victory": episode.end.state["phase"] == "victory",
        "phase": episode.end.state["phase"],
        "truncation": episode.end.truncation,
        "suffix_decisions": len(episode.choices),
    }


def summarize(rows: list[dict]) -> dict:
    greedy = np.asarray([row["greedy"]["victory"] for row in rows], dtype=float)
    sampled = np.asarray([[trial["victory"] for trial in row["sampled"]] for row in rows], dtype=float)
    delta = sampled.mean(axis=1) - greedy
    rng = np.random.default_rng(42)
    choices = rng.integers(len(rows), size=(10000, len(rows)))
    lower, upper = np.quantile(delta[choices].mean(axis=1), (0.025, 0.975))
    any_sample_win = sampled.any(axis=1)
    return {
        "entries": len(rows),
        "greedy_wins": int(greedy.sum()),
        "greedy_win_rate": float(greedy.mean()),
        "sampled_wins": int(sampled.sum()),
        "sampled_attempts": sampled.size,
        "sampled_win_rate": float(sampled.mean()),
        "sample_minus_greedy_rate": float(delta.mean()),
        "paired_entry_bootstrap_95": [float(lower), float(upper)],
        "any_sample_wins": int(any_sample_win.sum()),
        "sample_wins_on_greedy_losses": int(np.count_nonzero(any_sample_win & (greedy == 0))),
        "greedy_wins_with_all_samples_losing": int(np.count_nonzero((greedy == 1) & ~any_sample_win)),
        "greedy_truncations": sum(row["greedy"]["truncation"] is not None for row in rows),
        "sampled_truncations": sum(trial["truncation"] is not None for row in rows for trial in row["sampled"]),
    }


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--collection-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="fixed policy for all comparison arms")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--sample-repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027, help="first policy RNG seed")
    args = parser.parse_args()
    if min(args.workers, args.sample_repeats) < 1:
        parser.error("--workers and --sample-repeats must be positive")

    torch.set_num_threads(1)
    device = torch.device(args.device)
    encoder = RunEncoder()
    source = json.loads(args.source_report.read_text(encoding="utf-8"))
    start = perf_counter()
    entries = recover_entries(source, args.collection_checkpoint, encoder, device)
    recovery_s = perf_counter() - start

    model = RunTransformer(encoder).to(device)
    checkpoint.load_weights(args.checkpoint, model)
    seeds = list(entries)
    rng_seeds = list(range(args.seed, args.seed + args.sample_repeats))
    start = perf_counter()
    with ExitStack() as stack:
        envs = [RestoreBossEnv(stack.enter_context(Combat()), source["config"]["max_steps"], entries)
                for _ in range(min(args.workers, len(entries)))]
        greedy = [outcome(episode) for episode in policy_episodes(envs, encoder, seeds, model, device, greedy=True)]
        print(f"Greedy: {sum(row['victory'] for row in greedy)}/{len(entries)} won", flush=True)
        sampled = []
        for seed in rng_seeds:
            torch.manual_seed(seed)
            outcomes = [outcome(episode) for episode in policy_episodes(envs, encoder, seeds, model, device)]
            sampled.append(outcomes)
            print(f"Sample RNG {seed}: {sum(row['victory'] for row in outcomes)}/{len(entries)} won", flush=True)
        verified = sum(env.verified_entries for env in envs)
    if verified != len(entries) * (1 + args.sample_repeats):
        raise RuntimeError("not every continuation verified its Boss entry snapshot")

    rows = []
    for seed, direct, *samples in zip(seeds, greedy, *sampled, strict=True):
        entry = entries[seed]
        state = entry.state
        rows.append({
            "seed": seed,
            "encounter": state["combat"]["encounter"],
            "prefix_decisions": len(entry.prefix),
            "entry_hp": state["combat"]["player"]["hp"],
            "deck_size": len(state["deck"]),
            "potions": state["potions_held"],
            "greedy": direct,
            "sampled": samples,
        })
    per_boss = Counter(row["encounter"] for row in rows)
    report = {
        "scope": "Paired Act 3 Boss continuations from Ironclad A0 training runs",
        "source_report": str(args.source_report),
        "source_report_sha256": sha256(args.source_report),
        "collection_checkpoint_sha256": sha256(args.collection_checkpoint),
        "policy_checkpoint_sha256": sha256(args.checkpoint),
        "original_episodes_reproduced": len(source["ppo"][0]["episodes"]),
        "verified_entry_replays": verified,
        "workers": args.workers,
        "sample_rng_seeds": rng_seeds,
        "device": str(device),
        "torch_version": torch.__version__,
        "recovery_s": recovery_s,
        "evaluation_s": perf_counter() - start,
        "overall": summarize(rows),
        "by_boss": {boss: summarize([row for row in rows if row["encounter"] == boss])
                    for boss in sorted(per_boss)},
        "starts": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
