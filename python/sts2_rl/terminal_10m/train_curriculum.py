"""From-scratch or warm-started PPO on one binary objective per game."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median_low
from time import perf_counter

import torch

from combat import Combat
from . import checkpoint
from .curriculum import (
    CurriculumEnv,
    FIRST_FIGHT,
    MIXED, MIX_GOALS, mixed_assignment,
    next_target,
    next_target_boss_gate,
    parse_target,
    training_prefix,
)
from .curve import write
from .env import TrainingSeeds
from .learning import TrainingBatch, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder
from .rollout_pool import ParallelCurriculumPool
from .train import collection_summary, vram

CONFIG = dict(arm="F", init_seed=42, first_offset=12256, size=256, workers=32, max_steps=2500,
              learning_rate=5e-6, batch_size=64, epochs=1, entropy_coef=0.0, target_kl=0.01)

BOSS_GATE_DEFAULTS = dict(
    boss_arrive_promote=0.70,
    boss_pass_promote=0.20,
    boss_exit=0.50,
    floor_promote=0.75,
    demote_below=0.10,
)


def build_config(
    *,
    boss_gate: bool = False,
    mixed: bool = False,
    first_offset: int | None = None,
    initial: Path | None = None,
    initial_target: int = FIRST_FIGHT,
    size: int | None = None,
    batch_size: int | None = None,
    seed_prefix: str | None = None,
    boss_arrive_promote: float | None = None,
    boss_pass_promote: float | None = None,
    boss_exit: float | None = None,
) -> dict:
    cfg = dict(CONFIG)
    if first_offset is not None:
        cfg["first_offset"] = first_offset
    if size is not None:
        if size < 1:
            raise ValueError("size must be positive")
        cfg["size"] = size
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        cfg["batch_size"] = batch_size
    if seed_prefix is not None:
        if not seed_prefix.strip():
            raise ValueError("seed_prefix must be non-empty")
        cfg["seed_prefix"] = seed_prefix.strip()
    if boss_gate:
        cfg["arm"] = "F2"
        cfg.update(BOSS_GATE_DEFAULTS)
        for key, val in (
            ("boss_arrive_promote", boss_arrive_promote),
            ("boss_pass_promote", boss_pass_promote),
            ("boss_exit", boss_exit),
        ):
            if val is not None:
                if not 0.0 < val <= 1.0:
                    raise ValueError(f"{key} must be in (0, 1]")
                cfg[key] = val
    elif any(v is not None for v in (boss_arrive_promote, boss_pass_promote, boss_exit)):
        raise ValueError("boss threshold overrides require --boss-gate")
    if mixed:
        if boss_gate or initial_target != FIRST_FIGHT or cfg["size"] < len(MIX_GOALS):
            raise ValueError("mixed mode requires at least four games and no single target or gate")
        cfg.update(arm="F4", mixed_goals=list(MIX_GOALS))
    if initial is not None:
        cfg["initial_path"] = str(initial)
        cfg["initial_sha256"] = hashlib.sha256(initial.read_bytes()).hexdigest()
    if initial_target != FIRST_FIGHT:
        cfg["initial_target"] = initial_target
    return cfg


def run(
    out: Path,
    rounds: int,
    *,
    boss_gate: bool = False,
    mixed: bool = False,
    first_offset: int | None = None,
    initial: Path | None = None,
    initial_target: int = FIRST_FIGHT,
    size: int | None = None,
    batch_size: int | None = None,
    seed_prefix: str | None = None,
    boss_arrive_promote: float | None = None,
    boss_pass_promote: float | None = None,
    boss_exit: float | None = None,
    rollout_procs: int = 0,
    engines_per_proc: int = 16,
    bf16: bool = False,
):
    if rollout_procs < 0 or engines_per_proc < 1:
        raise ValueError("rollout_procs must be non-negative and engines_per_proc must be positive")
    cfg = build_config(
        boss_gate=boss_gate, mixed=mixed, first_offset=first_offset, initial=initial,
        initial_target=initial_target, size=size, batch_size=batch_size,
        seed_prefix=seed_prefix, boss_arrive_promote=boss_arrive_promote,
        boss_pass_promote=boss_pass_promote, boss_exit=boss_exit,
    )
    if mixed:
        initial_target = MIXED
    torch.set_num_threads(1)
    torch.manual_seed(cfg["init_seed"])
    split = (TrainingSeeds(prefix=cfg["seed_prefix"], unbounded=True)
             if "seed_prefix" in cfg else TrainingSeeds())
    first, size = cfg["first_offset"], cfg["size"]
    split.at(first + rounds * size - 1)
    device = torch.device("cuda")
    if bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    encoder = RunEncoder()
    model = RunTransformer(encoder).to(device)
    if initial is not None:
        checkpoint.load_weights(initial, model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], fused=bf16)
    state_file = out / "state.json"
    state = dict(config=cfg, parameters=sum(p.numel() for p in model.parameters()),
                 batches=[], victory_floor=None, path=str(out / "initial.pt"), target=initial_target)
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["config"] != cfg:
            raise ValueError("different curriculum settings")
        cursor, updates, saved = checkpoint.load(Path(state["path"]), model, optimizer, device)
        if (updates != len(state["batches"]) or cursor != first + updates * size
                or saved != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])):
            raise ValueError("curriculum checkpoint mismatch")
    else:
        checkpoint.save(out / "initial.pt", model, optimizer, device, next_seed=first, updates=0,
                        settings=dict(cfg, next_target=initial_target, victory_floor=None))
    batches = state["batches"]

    def publish(status):
        now = datetime.now().isoformat(timespec="seconds")
        write(state_file, json.dumps(state, allow_nan=False))
        chart = dict(status=status, updated=now, config=cfg, training=batches, dev=[], target=state["target"])
        write(out / "curve.json", json.dumps(chart, allow_nan=False))
        template = Path(__file__).with_name("curriculum.html").read_text()
        write(out / "index.html", template.replace("__DATA__", json.dumps(chart)))
        print(now, status, len(batches), flush=True)

    with ExitStack() as stack:
        pool = (
            stack.enter_context(ParallelCurriculumPool(rollout_procs, engines_per_proc, cfg["max_steps"]))
            if rollout_procs > 0 else None
        )
        engines = [] if pool is not None else [stack.enter_context(Combat()) for _ in range(cfg["workers"])]
        while len(batches) < rounds:
            if (out / "STOP").exists():
                publish("暂停")
                return
            if shutil.disk_usage(out).free < 4 * 1024**3:
                raise RuntimeError("less than 4 GiB disk space available")
            step = len(batches) + 1
            offset = first + (step - 1) * size
            target = state["target"]
            seeds = [split.at(offset + i) for i in range(size)]
            goals = mixed_assignment(batches, size, cfg["init_seed"]) if mixed else [target] * size
            assigned = dict(zip(seeds, goals, strict=True))
            publish(f"第 {step} 轮自然对局中")
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            if pool is not None:
                runs, progress = pool.collect(seeds, assigned, model, device, bf16=bf16)
            else:
                records = {}
                envs = [CurriculumEnv(e, cfg["max_steps"], assigned, records) for e in engines]
                runs = policy_episodes(envs, encoder, seeds, model, device, bf16=bf16)
                progress = [records[s] for s in seeds]
            summary = collection_summary(runs, perf_counter() - start)
            prefixes = [training_prefix(r, p) for r, p in zip(runs, progress, strict=True)]
            rows = summary.pop("episodes")
            for row, p, prefix in zip(rows, progress, prefixes, strict=True):
                row.update(asdict(p), target=assigned[row["seed"]], prefix_steps=len(prefix.choices),
                           goal_reward=int(p.hit is not None))
            write(out / f"runs-{step:03d}.json", json.dumps(rows, allow_nan=False))
            data = TrainingBatch.build(prefixes, ppo=True)
            del runs, prefixes
            publish(f"第 {step} 轮更新中")
            metrics = update(model, optimizer, data, device, batch_size=cfg["batch_size"],
                             epochs=cfg["epochs"], ppo=True, entropy_coef=cfg["entropy_coef"],
                             target_kl=cfg["target_kl"], bf16=bf16)
            del data
            ceiling = min((p.victory_floor for p in progress if p.victory_floor is not None),
                          default=state["victory_floor"])
            if state["victory_floor"] is not None:
                ceiling = min(state["victory_floor"], ceiling)
            extra = {}
            if mixed:
                following = MIXED
                extra["mix"] = [
                    dict(goal=g, count=goals.count(g),
                         hits=sum(r["goal_reward"] for r in rows if r["target"] == g),
                         steps=sum(r["prefix_steps"] for r in rows if r["target"] == g))
                    for g in MIX_GOALS
                ]
            elif boss_gate:
                following = next_target_boss_gate(
                    progress,
                    target,
                    ceiling,
                    boss_arrive_promote=cfg["boss_arrive_promote"],
                    boss_pass_promote=cfg["boss_pass_promote"],
                    boss_exit=cfg["boss_exit"],
                    floor_promote=cfg["floor_promote"],
                    demote_below=cfg["demote_below"],
                )
            else:
                following = next_target(progress, ceiling)
            path = out / f"tier-{step:03d}.pt"
            checkpoint.save(path, model, optimizer, device, next_seed=offset + size, updates=step,
                            settings=dict(cfg, next_target=following, victory_floor=ceiling))
            batches.append(dict(round=step, first=offset, games=step * size, size=size,
                                target=target, next_target=following, hits=sum(p.hit is not None for p in progress),
                                first_wins=sum(p.first_win is not None for p in progress),
                                median_reached=median_low(p.reached for p in progress),
                                median_cleared=median_low(p.cleared for p in progress),
                                mean_cleared=sum(p.cleared for p in progress) / size,
                                boss_arrivals=[sum(a in p.arrivals for p in progress) for a in (1, 2, 3)],
                                boss_passes=[sum(a in p.passes for p in progress) for a in (1, 2, 3)],
                                seconds=perf_counter() - start, **extra, **summary, **metrics, **vram(device)))
            state.update(target=following, victory_floor=ceiling, path=str(path))
            publish(f"第 {step} 轮已保存")
            print(json.dumps(batches[-1]), flush=True)
    publish("完成")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--mixed", action="store_true", help="mix retention and progression goals per game")
    parser.add_argument("--boss-gate", action="store_true")
    parser.add_argument("--initial", type=Path, default=None)
    parser.add_argument("--first-offset", type=int, default=None)
    parser.add_argument("--initial-target", type=parse_target, default=FIRST_FIGHT)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed-prefix", type=str, default=None)
    parser.add_argument("--boss-arrive-promote", type=float, default=None)
    parser.add_argument("--boss-pass-promote", type=float, default=None)
    parser.add_argument("--boss-exit", type=float, default=None)
    parser.add_argument("--rollout-procs", type=int, default=0,
                        help="spawn N CPU rollout processes (0 uses single-process legacy loop)")
    parser.add_argument("--engines-per-proc", type=int, default=16,
                        help="number of pipelined Combat engines per rollout process")
    parser.add_argument("--bf16", action="store_true",
                        help="use CUDA bfloat16 autocast, TF32 matmuls, and fused AdamW")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.rounds, boss_gate=args.boss_gate, mixed=args.mixed, first_offset=args.first_offset,
            initial=args.initial, initial_target=args.initial_target,
            size=args.size, batch_size=args.batch_size, seed_prefix=args.seed_prefix,
            boss_arrive_promote=args.boss_arrive_promote,
            boss_pass_promote=args.boss_pass_promote, boss_exit=args.boss_exit,
            rollout_procs=args.rollout_procs, engines_per_proc=args.engines_per_proc, bf16=args.bf16)


if __name__ == "__main__":
    main()
