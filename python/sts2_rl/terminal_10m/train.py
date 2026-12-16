"""Bounded full-run behavior cloning and PPO entry point."""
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
from .env import FullRunEnv, TrainingSeeds
from .learning import Episode, Teachers, TrainingBatch, policy_episode, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--init-checkpoint", type=Path, help="start a new BC run from model weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--teacher-start", type=int, default=0)
    parser.add_argument("--teacher-episodes", type=int, default=8)
    parser.add_argument("--bc-epochs", type=int, default=2)
    parser.add_argument("--bc-victory-weight", type=float, default=1.0,
                        help="policy loss weight for decisions in completed teacher victories")
    parser.add_argument("--ppo-start", type=int, default=10000)
    parser.add_argument("--ppo-updates", type=int, default=1, help="additional rollout batches")
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--rollout-workers", type=int, default=1, help="parallel simulator runs during PPO")
    parser.add_argument("--ppo-learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=2500, help="simulator steps per run")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    for name in ("teacher_episodes", "bc_epochs", "episodes_per_update", "rollout_workers",
                 "max_steps", "ppo_epochs", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.bc_victory_weight) or args.bc_victory_weight < 1:
        parser.error("--bc-victory-weight must be finite and at least 1")
    if not math.isfinite(args.ppo_learning_rate) or args.ppo_learning_rate <= 0:
        parser.error("--ppo-learning-rate must be finite and positive")
    if args.ppo_updates < 0:
        parser.error("--ppo-updates must be nonnegative")
    if args.resume is not None and args.ppo_updates == 0:
        parser.error("--resume requires at least one PPO rollout batch")
    return args


def vram(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
    }


def collection_summary(episodes: list[Episode], elapsed: float) -> dict:
    decisions = sum(len(episode.choices) for episode in episodes)
    combat = sum(episode.phases["combat"] for episode in episodes)
    return {
        "episodes": [episode.summary() for episode in episodes],
        "wins": sum(episode.end.state["phase"] == "victory" for episode in episodes),
        "losses": sum(episode.end.state["phase"] == "game_over" for episode in episodes),
        "truncations": sum(episode.end.truncation is not None for episode in episodes),
        "combat_decisions": combat,
        "macro_decisions": decisions - combat,
        "collection_s": elapsed,
        "decisions_per_s": decisions / elapsed,
    }


def main() -> None:
    args = get_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select --device cpu to run on the CPU")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    seeds = TrainingSeeds()
    encoder = RunEncoder()
    model = RunTransformer(encoder).to(device)
    if args.init_checkpoint is not None:
        checkpoint.load_weights(args.init_checkpoint, model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    settings = {name: getattr(args, name) for name in ("max_steps", "batch_size", "ppo_epochs", "episodes_per_update")}
    if args.rollout_workers != 1:
        settings["rollout_workers"] = args.rollout_workers
    if args.ppo_learning_rate != 1e-4:
        settings["ppo_learning_rate"] = args.ppo_learning_rate
    updates = 0
    next_seed = args.ppo_start
    if args.resume is not None:
        next_seed, updates, restored = checkpoint.load(args.resume, model, optimizer, device)
        if updates > 0 and settings != restored:
            raise ValueError(f"resume requires the saved rollout and update settings: {restored}")

    teacher_seeds = [] if args.resume is not None else [
        seeds.at(i) for i in range(args.teacher_start, args.teacher_start + args.teacher_episodes)
    ]
    requested_ppo_episodes = args.ppo_updates * args.episodes_per_update
    if requested_ppo_episodes:
        seeds.at(next_seed)
        seeds.at(next_seed + requested_ppo_episodes - 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "checkpoint.pt"
    report_path = args.out_dir / "report.json"

    report = {
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gamma": 1.0,
        "gae_lambda": 1.0,
        "config": vars(args),
        "start_update": updates,
        "start_ppo_seed_offset": next_seed,
        "behavior_cloning": None,
        "ppo": [],
    }
    print(f"{report['parameter_count']:,} parameters on {device}", flush=True)

    def record() -> None:
        report["next_ppo_seed_offset"] = next_seed
        report["completed_ppo_updates"] = updates
        checkpoint.save(checkpoint_path, model, optimizer, device,
                        next_seed=next_seed, updates=updates, settings=settings)
        report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    with ExitStack() as stack:
        env = FullRunEnv(stack.enter_context(Combat()), max_steps=args.max_steps)
        if teacher_seeds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            teachers = Teachers()
            start = perf_counter()
            episodes = [teachers.play(env, encoder, seed) for seed in teacher_seeds]
            summary = collection_summary(episodes, perf_counter() - start)
            summary["combat_teacher_fallbacks"] = teachers.combat.fallback_count
            print(f"Teachers: {len(episodes)} runs, {summary['wins']} wins, "
                  f"{summary['decisions_per_s']:.1f} decisions/s", flush=True)
            data = TrainingBatch.build(episodes, ppo=False)
            del episodes
            start = perf_counter()
            summary["update"] = update(model, optimizer, data, device,
                                       batch_size=args.batch_size, epochs=args.bc_epochs, ppo=False,
                                       bc_victory_weight=args.bc_victory_weight)
            summary["update_s"] = perf_counter() - start
            summary.update(vram(device))
            report["behavior_cloning"] = summary
            record()
            del data
            print(f"BC finished: {summary['update']['optimizer_steps']} optimizer steps "
                  f"in {summary['update_s']:.1f}s", flush=True)

        if args.ppo_updates:
            for group in optimizer.param_groups:
                group["lr"] = args.ppo_learning_rate
            workers = min(args.rollout_workers, args.episodes_per_update)
            envs = [env] + [FullRunEnv(stack.enter_context(Combat()), max_steps=args.max_steps)
                            for _ in range(workers - 1)]
        for attempt in range(1, args.ppo_updates + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            rollout_seeds = [seeds.at(i) for i in range(next_seed, next_seed + args.episodes_per_update)]
            if len(envs) == 1:
                episodes = [policy_episode(env, encoder, seed, model, device) for seed in rollout_seeds]
            else:
                episodes = policy_episodes(envs, encoder, rollout_seeds, model, device)
            next_seed += args.episodes_per_update
            summary = collection_summary(episodes, perf_counter() - start)
            summary["attempt"] = attempt
            data = TrainingBatch.build(episodes, ppo=True)
            summary["dropped_runs"] = sum(not e.end.terminated and e.bootstrap is None for e in episodes)
            del episodes
            if data.actions:
                start = perf_counter()
                summary["update"] = update(model, optimizer, data, device,
                                           batch_size=args.batch_size, epochs=args.ppo_epochs, ppo=True)
                summary["update_s"] = perf_counter() - start
                updates += 1
            else:
                summary["update_skipped"] = "no transitions with a valid return target"
            summary["completed_updates"] = updates
            summary.update(vram(device))
            report["ppo"].append(summary)
            record()
            del data
            print(f"PPO batch {attempt}: {args.episodes_per_update} runs, {summary['wins']} wins, "
                  f"{summary['truncations']} truncations, {summary['decisions_per_s']:.1f} decisions/s, "
                  f"{updates} total updates", flush=True)

    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
