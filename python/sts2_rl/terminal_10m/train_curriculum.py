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
from . import checkpoint, ancient_inputs
from .curriculum import (
    CurriculumEnv,
    FIRST_FIGHT,
    MILESTONE_GOALS,
    MILESTONE_NAMES,
    MIXED, MIX_GOALS, MULTI_HEAD,
    milestone_weights,
    mixed_assignment,
    next_target,
    next_target_boss_gate,
    parse_target,
    training_prefix,
)
from .curve import write
from .dashboard import render_dashboard
from .env import TrainingSeeds
from .learning import (
    MultiHeadTrainingBatch,
    TrainingBatch,
    policy_episodes,
    update,
    update_multihead,
)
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
    multi_head: bool = False,
    first_offset: int | None = None,
    initial: Path | None = None,
    initial_target: int = FIRST_FIGHT,
    size: int | None = None,
    batch_size: int | None = None,
    epochs: int | None = None,
    seed_prefix: str | None = None,
    boss_arrive_promote: float | None = None,
    boss_pass_promote: float | None = None,
    boss_exit: float | None = None,
    gamma: float = 0.996,
    gae_lambda: float = 0.95,
    victory_min_weight: float = 0.25,
    critic_warmup_rounds: int = 2,
    critic_warmup_lr: float = 1e-4,
    critic_warmup_epochs: int = 1,
    value_coef: float = 0.5,
    vf_clip: float = 0.25,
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
    if epochs is not None:
        if epochs < 1:
            raise ValueError("epochs must be positive")
        cfg["epochs"] = epochs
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
        if boss_gate or multi_head or initial_target != FIRST_FIGHT or cfg["size"] < len(MIX_GOALS):
            raise ValueError("mixed mode requires at least four games and no single target, gate, or multi-head")
        cfg.update(arm="F4", mixed_goals=list(MIX_GOALS))
    if multi_head:
        if boss_gate or mixed or initial_target != FIRST_FIGHT:
            raise ValueError("multi-head mode cannot be combined with single target, boss-gate, or mixed mode")
        if not 0.0 < gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        if not 0.0 <= victory_min_weight < 1.0:
            raise ValueError("victory_min_weight must be in [0, 1)")
        if critic_warmup_rounds < 0 or critic_warmup_lr <= 0 or critic_warmup_epochs < 1 or value_coef <= 0 or vf_clip < 0:
            raise ValueError("invalid critic warmup, value_coef, or vf_clip settings")
        cfg.update(
            arm="F5",
            multi_head_goals=list(MILESTONE_GOALS),
            num_value_heads=len(MILESTONE_GOALS),
            gamma=gamma,
            gae_lambda=gae_lambda,
            victory_min_weight=victory_min_weight,
            critic_warmup_rounds=critic_warmup_rounds,
            critic_warmup_lr=critic_warmup_lr,
            critic_warmup_epochs=critic_warmup_epochs,
            value_coef=value_coef,
            vf_clip=vf_clip,
        )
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
    packed_rollouts: bool = True,
    boss_gate: bool = False,
    mixed: bool = False,
    multi_head: bool = False,
    first_offset: int | None = None,
    initial: Path | None = None,
    initial_target: int = FIRST_FIGHT,
    size: int | None = None,
    batch_size: int | None = None,
    epochs: int | None = None,
    seed_prefix: str | None = None,
    boss_arrive_promote: float | None = None,
    boss_pass_promote: float | None = None,
    boss_exit: float | None = None,
    gamma: float = 0.996,
    gae_lambda: float = 0.95,
    victory_min_weight: float = 0.25,
    critic_warmup_rounds: int = 2,
    critic_warmup_lr: float = 1e-4,
    critic_warmup_epochs: int = 1,
    value_coef: float = 0.5,
    vf_clip: float = 0.25,
    rollout_procs: int = 0,
    engines_per_proc: int = 16,
    bf16: bool = False,
    keep_every: int = 0,
    p0: bool = False,
    device_name: str = "cuda",
    f6: bool = False,
    f7: bool = False,
    f8: bool = False,
    f9: bool = False,
    v4: bool = False,
    v5: bool = False,
    v6: bool = False,
):
    if rollout_procs < 0 or engines_per_proc < 1 or keep_every < 0:
        raise ValueError("rollout_procs and keep_every must be non-negative and engines_per_proc positive")
    if sum((v4, v5, v6)) > 1:
        raise ValueError("select exactly one visible layout")
    visible = v4 or v5 or v6
    if visible and not f8:
        raise ValueError("visible layouts require --f8 and matching parent weights")
    if f9:
        from ..optim import it17_dual_gae
        if f8 or f7 or f6 or p0 or initial is None or first_offset is None or critic_warmup_rounds:
            raise ValueError("use --f9 --initial F8.pt --first-offset NEXT --critic-warmup-rounds 0")
        if batch_size not in (None, 256) or epochs not in (None, 1):
            raise ValueError("F9 uses batch 256 and one epoch")
    adaptive = f8 or f9
    if adaptive:
        from ..optim import it16_adaptive
        if f7 or batch_size not in (None, 256) or epochs not in (None, 1):
            raise ValueError("--f8 uses batch 256, one epoch and a F7 v3 parent")
        f7, batch_size = True, 256
    strict_run = None
    if f7:
        if f6 or initial is None or first_offset is None or critic_warmup_rounds:
            parent = "--f8 --initial F7.pt" if f8 else "--f7 --initial F6.pt"
            raise ValueError(f"use {parent} --first-offset NEXT --critic-warmup-rounds 0")
        from .f7 import configure, parent_history, preflight, validate_parent
        engine, digest = preflight()
        strict_run = (engine, out)
        f6 = True
    if f6:
        if p0:
            raise ValueError("F6 cannot be combined with --p0")
        multi_head = True
        if seed_prefix is None:
            seed_prefix = "F6HUD"
    cfg = build_config(
        boss_gate=boss_gate, mixed=mixed, multi_head=multi_head, first_offset=first_offset, initial=initial,
        initial_target=initial_target, size=size, batch_size=batch_size, epochs=epochs,
        seed_prefix=seed_prefix, boss_arrive_promote=boss_arrive_promote,
        boss_pass_promote=boss_pass_promote, boss_exit=boss_exit,
        gamma=gamma, gae_lambda=gae_lambda, victory_min_weight=victory_min_weight,
        critic_warmup_rounds=critic_warmup_rounds, critic_warmup_lr=critic_warmup_lr,
        critic_warmup_epochs=critic_warmup_epochs, value_coef=value_coef, vf_clip=vf_clip,
    )
    if mixed:
        initial_target = MIXED
    elif multi_head:
        initial_target = MULTI_HEAD
    torch.set_num_threads(1)
    torch.manual_seed(cfg["init_seed"])
    split = (TrainingSeeds(prefix=cfg["seed_prefix"], unbounded=True)
             if "seed_prefix" in cfg else TrainingSeeds())
    first, size = cfg["first_offset"], cfg["size"]
    split.at(first + rounds * size - 1)
    if f6:
        cfg.update(arm="F6", relic_display=True, identity_version=1)
    if f7:
        cfg.update(arm="F7", input_version=3, vocabulary_sha256=digest)
    if adaptive:
        it16_adaptive.configure(cfg)
    if f9:
        it17_dual_gae.configure(cfg)
    if visible:
        cfg["input_version"] = 6 if v6 else 5 if v5 else 4
        cfg["visible_schema"] = (ancient_inputs.schema(v6) if v5 or v6 else hashlib.sha256(
            Path(__file__).with_name("visible_v4.py").read_bytes()).hexdigest())
    device = torch.device(device_name)
    if bf16 and device.type != "cuda":
        raise ValueError("--bf16 requires CUDA")
    if bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if p0:
        if not multi_head or not (out / "state.json").exists():
            raise ValueError("--p0 requires a migrated multi-head run from migrate_p0")
        cfg["p0"] = True
    guard = configure(*strict_run) if f7 else None
    encoder = (ancient_inputs.AncientEncoder(guard=guard) if v6 else
               RunEncoder(p0=p0, f6=f6, event_offers=f7, v4=v4, v5=v5, guard=guard))
    model = RunTransformer(
        encoder,
        num_value_heads=cfg.get("num_value_heads", 1),
        value_logits=multi_head,
    ).to(device)
    if initial is not None and not p0 and not f7:
        checkpoint.load_weights(initial, model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], fused=bf16)
    state_file = out / "state.json"
    state = dict(config=cfg, parameters=sum(p.numel() for p in model.parameters()),
                 batches=[], victory_floor=None, path=str(out / "initial.pt"), target=initial_target)
    if state_file.exists():
        state = json.loads(state_file.read_text())
        state["parameters"] = sum(p.numel() for p in model.parameters())
        if state["config"] != cfg:
            raise ValueError("different curriculum settings")
        cursor, updates, saved = checkpoint.load(Path(state["path"]), model, optimizer, device)
        if (updates != len(state["batches"]) or cursor != first + updates * size
                or saved != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])):
            raise ValueError("curriculum checkpoint mismatch")
    else:
        if f7:
            if (out / "initial.pt").exists():
                raise FileExistsError(f"incomplete {cfg['arm']} run, preserve the initial checkpoint")
            cursor, updates, saved = checkpoint.load(initial, model, optimizer, device, from_v3=v4, from_v4=v5, from_v5=v6)
            if f9:
                state["parent_controller"] = it17_dual_gae.controller_history(
                    initial, cursor, updates, saved, cfg, optimizer)
            elif visible:
                if v5 and saved.get("visible_schema") != hashlib.sha256(
                        Path(__file__).with_name("visible_v4.py").read_bytes()).hexdigest():
                    raise ValueError("parent v4 input schema changed")
                if (saved.get("arm") != "F8" or saved["input_version"] != cfg["input_version"] - 1
                        or cursor != first or cursor != saved["first_offset"] + updates * size
                        or any(saved[k] != cfg[k] for k in cfg if k not in
                               ("input_version", "first_offset", "initial_path", "initial_sha256", "visible_schema"))):
                    raise ValueError("visible fork requires matching F8 parent, config and cursor")
                history = json.loads(initial.with_name("state.json").read_text())["batches"]
                window = history[max(0, updates - cfg["lr_window"]):updates]
                if not window or window[-1]["round"] != updates or window[-1]["next_lr"] != optimizer.param_groups[0]["lr"]:
                    raise ValueError("missing or mismatched parent LR history")
                state["parent_controller"] = window
            elif f8:
                it16_adaptive.validate_parent(cursor, updates, saved, cfg)
                for group in optimizer.param_groups:
                    group["lr"] = cfg["learning_rate"]
            else:
                validate_parent(cursor, updates, saved, cfg)
            state.update(parent_updates=updates, victory_floor=saved["victory_floor"],
                         parent_history=parent_history(initial, updates, saved))
        checkpoint.save(out / "initial.pt", model, optimizer, device, next_seed=first, updates=0,
                        settings=dict(cfg, next_target=initial_target, victory_floor=state["victory_floor"]))
    batches = state["batches"]

    def publish(status):
        now = datetime.now().isoformat(timespec="seconds")
        write(state_file, json.dumps(state, allow_nan=False))
        chart = dict(status=status, updated=now, config=cfg, training=batches, dev=[], target=state["target"])
        write(out / "curve.json", json.dumps(chart, allow_nan=False))
        template = Path(__file__).with_name("curriculum.html").read_text()
        write(out / "index.html", render_dashboard(template, chart))
        print(now, status, len(batches), flush=True)

    with ExitStack() as stack:
        pool = (
            stack.enter_context(ParallelCurriculumPool(
                rollout_procs, engines_per_proc, cfg["max_steps"], p0=p0, f6=f6, strict_run=strict_run, v4=v4, v5=v5, v6=v6,
            ))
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
            goals = (
                mixed_assignment(batches, size, cfg["init_seed"]) if mixed
                else [MULTI_HEAD] * size if multi_head
                else [target] * size
            )
            assigned = dict(zip(seeds, goals, strict=True))
            publish(f"第 {step} 轮自然对局中")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            if pool is not None:
                runs, progress = pool.collect(
                    seeds, assigned, model, device, bf16=bf16, packed=multi_head and packed_rollouts,
                )
            else:
                records = {}
                envs = [CurriculumEnv(e, cfg["max_steps"], assigned, records) for e in engines]
                runs = policy_episodes(envs, encoder, seeds, model, device, bf16=bf16)
                progress = [records[s] for s in seeds]
            collected = perf_counter()
            summary = collection_summary(runs, collected - start)
            rows = summary.pop("episodes")
            if multi_head:
                for row, p, run_ep in zip(rows, progress, runs, strict=True):
                    row.update(
                        asdict(p),
                        target=MULTI_HEAD,
                        prefix_steps=len(run_ep.choices),
                        goal_reward=int(p.victory_floor is not None),
                    )
                write(out / f"runs-{step:03d}.json", json.dumps(rows, allow_nan=False))
                data = MultiHeadTrainingBatch.build(
                    runs, progress,
                    num_heads=cfg["num_value_heads"],
                    gamma=cfg["gamma"],
                    gae_lambda=cfg["gae_lambda"],
                    victory_long_lambda=cfg.get("victory_long_lambda"),
                    victory_long_weight=cfg.get("victory_long_weight", 0.0),
                )
                del runs
                is_warmup = step <= cfg["critic_warmup_rounds"]
                weights = milestone_weights(state.get("parent_history", []) + batches[-10:], cfg["victory_min_weight"])
                publish(f"第 {step} 轮{'Critic预热中' if is_warmup else '更新中'}")
                update_start = perf_counter()
                metrics = update_multihead(
                    model, optimizer, data, device,
                    head_weights=weights,
                    batch_size=cfg["batch_size"],
                    epochs=cfg["critic_warmup_epochs"] if is_warmup else cfg["epochs"],
                    entropy_coef=cfg["entropy_coef"],
                    value_coef=cfg["value_coef"],
                    vf_clip=cfg["vf_clip"],
                    target_kl=cfg["target_kl"],
                    bf16=bf16,
                    kl_interval=cfg.get("kl_interval", 32),
                    probe_size=cfg.get("kl_probe_size", 512),
                    log_diagnostics=adaptive,
                    critic_only=is_warmup,
                    critic_warmup_lr=cfg["critic_warmup_lr"],
                )
                if adaptive:
                    history = state["parent_controller"] + batches[-cfg["lr_window"]:] if f9 else state.get("parent_controller", []) + batches
                    it16_adaptive.adjust(optimizer, cfg, history, metrics)
                    if data.trace_metrics:
                        metrics.update(data.trace_metrics)
                updated = perf_counter()
                del data
            else:
                prefixes = [training_prefix(r, p) for r, p in zip(runs, progress, strict=True)]
                for row, p, prefix in zip(rows, progress, prefixes, strict=True):
                    row.update(asdict(p), target=assigned[row["seed"]], prefix_steps=len(prefix.choices),
                               goal_reward=int(p.hit is not None))
                write(out / f"runs-{step:03d}.json", json.dumps(rows, allow_nan=False))
                data = TrainingBatch.build(prefixes, ppo=True)
                del runs, prefixes
                publish(f"第 {step} 轮更新中")
                update_start = perf_counter()
                metrics = update(model, optimizer, data, device, batch_size=cfg["batch_size"],
                                 epochs=cfg["epochs"], ppo=True, entropy_coef=cfg["entropy_coef"],
                                 target_kl=cfg["target_kl"], bf16=bf16)
                updated = perf_counter()
                del data
            ceiling = min((p.victory_floor for p in progress if p.victory_floor is not None),
                          default=state["victory_floor"])
            if state["victory_floor"] is not None:
                ceiling = min(state["victory_floor"], ceiling)
            extra = dict(input_errors=0, inputs_checked=summary["combat_decisions"] + summary["macro_decisions"]) if f7 else {}
            if multi_head:
                following = MULTI_HEAD
                extra["value_heads"] = list(MILESTONE_NAMES)
            elif mixed:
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
            save_start = perf_counter()
            checkpoint.save(path, model, optimizer, device, next_seed=offset + size, updates=step,
                            settings=dict(cfg, next_target=following, victory_floor=ceiling))
            saved = perf_counter()
            hits = (
                sum(p.victory_floor is not None for p in progress) if multi_head
                else sum(p.hit is not None for p in progress)
            )
            batches.append(dict(round=step, first=offset, games=step * size, size=size,
                                target=target, next_target=following, hits=hits,
                                first_wins=sum(p.first_win is not None for p in progress),
                                median_reached=median_low(p.reached for p in progress),
                                median_cleared=median_low(p.cleared for p in progress),
                                mean_cleared=sum(p.cleared for p in progress) / size,
                                boss_arrivals=[sum(a in p.arrivals for p in progress) for a in (1, 2, 3)],
                                boss_passes=[sum(a in p.passes for p in progress) for a in (1, 2, 3)],
                                prepare_s=update_start - collected, update_s=updated - update_start,
                                checkpoint_s=saved - save_start,
                                seconds=perf_counter() - start, **extra, **summary, **metrics, **vram(device)))
            state.update(target=following, victory_floor=ceiling, path=str(path))
            publish(f"第 {step} 轮已保存")
            if keep_every > 0 and step > 1 and (step - 1) % keep_every != 0:
                (out / f"tier-{step - 1:03d}.pt").unlink(missing_ok=True)
            print(json.dumps(batches[-1]), flush=True)
    publish("完成")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--mixed", action="store_true", help="mix retention and progression goals per game")
    parser.add_argument("--f9", action="store_true", help="fork F8 with dual victory GAE")
    parser.add_argument("--v6", action="store_true", help="continue F8 v5 with ancient pickup offers")
    parser.add_argument("--v5", action="store_true", help="continue F8 v4 with corrected public inputs")
    parser.add_argument("--v4", action="store_true", help="fork an F8 v3 checkpoint with visible combat memory")
    parser.add_argument("--f8", action="store_true", help="arm C: fork F7 v3 with adaptive AdamW LR")
    parser.add_argument("--f7", action="store_true", help="fork F6 with optimizer state and strict v3 inputs")
    parser.add_argument("--f6", action="store_true", help="F5 five-head PPO with visible relic state")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--p0", action="store_true", help="resume a migrated F5 run with visible counters and card flags")
    parser.add_argument("--no-packed-rollouts", action="store_true",
                        help="use original worker messages in parallel multi-head training")
    parser.add_argument("--multi-head", action="store_true",
                        help="F5: 5-head BCE milestone critic with per-head GAE and full-game Victory training")
    parser.add_argument("--boss-gate", action="store_true")
    parser.add_argument("--initial", type=Path, default=None)
    parser.add_argument("--first-offset", type=int, default=None)
    parser.add_argument("--initial-target", type=parse_target, default=FIRST_FIGHT)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed-prefix", type=str, default=None)
    parser.add_argument("--boss-arrive-promote", type=float, default=None)
    parser.add_argument("--boss-pass-promote", type=float, default=None)
    parser.add_argument("--boss-exit", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=0.996)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--victory-min-weight", type=float, default=0.25)
    parser.add_argument("--critic-warmup-rounds", type=int, default=2)
    parser.add_argument("--critic-warmup-lr", type=float, default=1e-4)
    parser.add_argument("--critic-warmup-epochs", type=int, default=1)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--vf-clip", type=float, default=0.25,
                        help="logit-space PPO value clipping radius during joint multi-head updates (0 disables)")
    parser.add_argument("--rollout-procs", type=int, default=0,
                        help="spawn N CPU rollout processes (0 uses single-process legacy loop)")
    parser.add_argument("--engines-per-proc", type=int, default=16,
                        help="number of pipelined Combat engines per rollout process")
    parser.add_argument("--bf16", action="store_true",
                        help="use CUDA bfloat16 autocast, TF32 matmuls, and fused AdamW")
    parser.add_argument("--keep-every", type=int, default=0,
                        help="retain tier-NNN.pt every N rounds plus latest (0 keeps all)")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.rounds, boss_gate=args.boss_gate, mixed=args.mixed, multi_head=args.multi_head,
            packed_rollouts=not args.no_packed_rollouts,
            first_offset=args.first_offset, initial=args.initial, initial_target=args.initial_target,
            size=args.size, batch_size=args.batch_size, epochs=args.epochs, seed_prefix=args.seed_prefix,
            boss_arrive_promote=args.boss_arrive_promote,
            boss_pass_promote=args.boss_pass_promote, boss_exit=args.boss_exit,
            gamma=args.gamma, gae_lambda=args.gae_lambda, victory_min_weight=args.victory_min_weight,
            critic_warmup_rounds=args.critic_warmup_rounds, critic_warmup_lr=args.critic_warmup_lr,
            critic_warmup_epochs=args.critic_warmup_epochs, value_coef=args.value_coef, vf_clip=args.vf_clip,
            rollout_procs=args.rollout_procs, engines_per_proc=args.engines_per_proc, bf16=args.bf16,
            keep_every=args.keep_every, p0=args.p0, device_name=args.device, f6=args.f6, f7=args.f7, f8=args.f8, f9=args.f9,
            v4=args.v4, v5=args.v5, v6=args.v6)


if __name__ == "__main__":
    main()
