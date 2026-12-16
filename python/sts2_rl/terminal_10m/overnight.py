"""Adaptive full-run PPO with independent periodic dev evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import lru_cache
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from combat import Combat

from . import checkpoint
from .curve import render, summarize, write
from .env import FullRunEnv, TrainingSeeds
from .evaluate import load_split
from .evaluate_boss import sha256
from .learning import TrainingBatch, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder
from .train import collection_summary, vram

START = 12256
POOL = 100000 - START
MAX_PASSES = 4
SIZE = 256
SETTINGS = dict(max_steps=2500, batch_size=64, ppo_epochs=1, episodes_per_update=SIZE,
                rollout_workers=32, ppo_learning_rate=5e-6)


@lru_cache(maxsize=1)
def permutation(epoch: int) -> np.ndarray:
    return np.random.default_rng(4096 + epoch).permutation(POOL)


def training_offsets(games: int, size: int) -> list[int]:
    epoch, offset = divmod(games, POOL)
    if epoch >= MAX_PASSES or offset + size > POOL:
        raise ValueError("batch exceeds training pass")
    if epoch == 0:
        return list(range(START + offset, START + offset + size))
    return (START + permutation(epoch)[offset:offset + size]).tolist()


def next_size(points: list[dict]) -> int:
    if not points:
        return SIZE
    size = points[-1].get("size", SIZE)
    recent = points[-4:]
    if size < 1024 and len(recent) == 4 and all(p.get("size", SIZE) == size for p in recent):
        # Compare the last two checkpoints with the preceding pair on identical draws.
        a, b, c, d = (p["wins"] for p in recent)
        if c + d <= a + b + 1:
            return size * 2
    return size


def tier(step: int, games: int, points: list[dict]) -> bool:
    if step in (0, 1, 2, 4) or games % POOL == 0:
        return True
    if not points:
        return True
    # Check earlier after changing the batch size or a large change in dev wins.
    since = step - points[-1]["round"]
    changed = next_size(points) != points[-1].get("size", SIZE)
    jump = len(points) >= 2 and abs(points[-1]["wins"] - points[-2]["wins"]) >= 5
    return since >= (2 if changed or jump else 4)


def evaluate(out: Path, path: Path, step: int, games: int, size: int) -> dict:
    def sample(seed):
        dest = out / f"dev-{step:03d}-{seed}.json"
        subprocess.run([sys.executable, "-m", "sts2_rl.terminal_10m.evaluate", "--checkpoint", str(path),
                        "--workers", "16", "--split", "dev", "--sample", "--seed", str(seed),
                        "--out", str(dest)], check=True, timeout=300)
        return json.loads(dest.read_text())

    with ThreadPoolExecutor(3) as pool:
        reports = list(pool.map(sample, range(1, {256: 4, 512: 7, 1024: 10}[size])))
    seeds, digest = load_split("dev")[0], sha256(path)
    core = summarize(reports[:3], seeds, digest, step)
    core["act1"] = sum(r["act1_clears"] for r in reports[:3])
    full = summarize(reports, seeds, digest, step)
    core.update(games=games, size=size, expanded_wins=full["wins"], expanded_attempts=full["attempts"],
                expanded_step_limits=full["step_limits"])
    return core


def reference_schedule(directory: Path, digest: str, *, match_no_entropy: bool = False) -> dict:
    state = json.loads((directory / "state.json").read_text())
    manifest = state["manifest"]
    if (manifest["sha256"] != digest or manifest["start"] != START or manifest["settings"] != SETTINGS
            or manifest.get("entropy_coef", 0.01) != (0.0 if match_no_entropy else 0.01)
            or manifest.get("target_kl") is not None):
        raise ValueError("incompatible control run")
    sizes = [b.get("size", SIZE) for b in state["batches"]]
    points = []
    for p in state["points"]:
        step = p["round"]
        if p["games"] != sum(sizes[:step]):
            raise ValueError("control evaluation is off schedule")
        clears = sum(json.loads((directory / f"dev-{step:03d}-{i}.json").read_text())["act1_clears"]
                     for i in (1, 2, 3))
        points.append(dict(round=step, games=p["games"], wins=p["wins"], act1=clears))
    if match_no_entropy and points:
        # The control may have paused between two evaluation checkpoints.
        sizes = sizes[:points[-1]["round"]]
    if not sizes or not points or points[-1]["round"] != len(sizes):
        raise ValueError("control must end at a completed evaluation")
    result = {"sizes": sizes, "points": points}
    if match_no_entropy:
        result["label"] = "B"
    return result


def run(out: Path, initial: Path, entropy_coef: float = 0.01, control: Path | None = None,
        target_kl: float | None = None) -> None:
    state_file = out / "state.json"
    manifest = dict(initial=str(initial), sha256=sha256(initial), start=START,
                    pool=POOL, passes=MAX_PASSES, settings=SETTINGS)
    if entropy_coef != 0.01:
        manifest["entropy_coef"] = entropy_coef
    if target_kl is not None:
        manifest["target_kl"] = target_kl
    reference = reference_schedule(control, manifest["sha256"], match_no_entropy=target_kl is not None) if control else None
    if reference:
        manifest["reference"] = reference
    sizes = reference["sizes"] if reference else []
    checks = {p["round"] for p in reference["points"]} if reference else set()
    state = dict(manifest=manifest, batches=[], points=[], path=str(initial))
    if state_file.exists():
        state = json.loads(state_file.read_text())
        previous = state["manifest"]
        if "deadline" in previous and len(state["batches"]) <= 1:
            previous.pop("deadline")
            previous.pop("limit")
            previous.update(pool=POOL, passes=MAX_PASSES)
        if previous != manifest:
            raise ValueError("refusing to mix different experiments")
    batches, points = state["batches"], state["points"]

    def scheduled(step, games):
        if reference and step <= len(sizes):
            return step in checks
        return tier(step, games, points)

    def publish(status):
        write(state_file, json.dumps(state, allow_nan=False))
        render(out, status, batches, points, entropy_coef, reference)
        print(datetime.now().isoformat(timespec="seconds"), status, len(batches), flush=True)

    try:
        torch.set_num_threads(1)
        split = TrainingSeeds()
        split.at(START + POOL - 1)
        device = torch.device("cuda")
        encoder = RunEncoder()
        model = RunTransformer(encoder).to(device)
        optimizer = torch.optim.AdamW(model.parameters())
        frozen = None
        if target_kl is not None:
            frozen = RunTransformer(encoder).to(device).requires_grad_(False).eval()
            checkpoint.load_weights(initial, frozen)
        cursor, updates, restored = checkpoint.load(Path(state["path"]), model, optimizer, device)
        games = sum(b.get("size", SIZE) for b in batches)
        if batches and restored.get("target_kl") != target_kl:
            raise RuntimeError("checkpoint KL configuration mismatch")
        if batches and cursor != START + games:
            raise RuntimeError("checkpoint cursor mismatch")
        if not batches and cursor > START:
            raise ValueError("checkpoint has already trained beyond the starting seed")
        for group in optimizer.param_groups:
            group["lr"] = SETTINGS["ppo_learning_rate"]
        with ExitStack() as stack:
            envs = [FullRunEnv(stack.enter_context(Combat()), SETTINGS["max_steps"])
                    for _ in range(SETTINGS["rollout_workers"])]
            while True:
                step = len(batches)
                if (out / "STOP").exists():
                    publish("暂停")
                    return
                final = games >= MAX_PASSES * POOL
                if scheduled(step, games) and (not points or points[-1]["round"] != step):
                    publish("开发集评估中")
                    point = evaluate(out, Path(state["path"]), step, games, batches[-1].get("target", SIZE) if batches else SIZE)
                    points.append(point)
                    publish(f"开发集通关 {point['wins']}/180")
                    continue
                if final:
                    publish("完成")
                    return
                if shutil.disk_usage(out).free < 4 * 1024**3:
                    raise RuntimeError("less than 4 GiB disk space available")
                target = sizes[step] if step < len(sizes) else next_size(points)
                size = min(target, POOL - games % POOL)
                publish(f"第 {step + 1} 轮采集中 · {size} 局")
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                offsets = training_offsets(games, size)
                seeds = [split.at(j) for j in offsets]
                episodes = policy_episodes(envs, encoder, seeds, model, device)
                summary = collection_summary(episodes, time.perf_counter() - start)
                write(out / f"runs-{step+1:03d}.json", json.dumps(summary.pop("episodes")))
                data = TrainingBatch.build(episodes, ppo=True)
                del episodes
                publish(f"第 {step + 1} 轮更新中")
                metrics = update(model, optimizer, data, device, batch_size=SETTINGS["batch_size"],
                                 epochs=SETTINGS["ppo_epochs"], ppo=True, entropy_coef=entropy_coef,
                                 target_kl=target_kl, reference=frozen)
                del data
                step += 1
                updates += 1
                games += size
                path = out / (f"tier-{step:03d}.pt" if scheduled(step, games) else f"rolling-{step % 2}.pt")
                checkpoint.save(path, model, optimizer, device, next_seed=START + games,
                                updates=updates, settings=dict(SETTINGS, episodes_per_update=size,
                                                               adaptive_games=games, entropy_coef=entropy_coef,
                                                               target_kl=target_kl))
                batches.append(dict(round=step, first=offsets[0], size=size, target=target,
                                    games=games, seconds=time.perf_counter() - start,
                                    **summary, **metrics, **vram(device)))
                state["path"] = str(path)
                publish(f"第 {step} 轮已保存")
    except Exception:
        render(out, "失败", batches, points, entropy_coef, reference)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--no-entropy", action="store_true", help="remove the PPO entropy bonus")
    parser.add_argument("--control", type=Path, help="match batch sizes and evaluation rounds of this frozen run")
    parser.add_argument("--target-kl", type=float, help="stop PPO updates at this mean rollout-policy KL")
    args = parser.parse_args()
    if args.target_kl is not None and (not args.no_entropy or not np.isfinite(args.target_kl) or args.target_kl <= 0):
        parser.error("KL experiment requires --no-entropy and a finite positive --target-kl")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.initial, 0.0 if args.no_entropy else 0.01, args.control, args.target_kl)


if __name__ == "__main__":
    main()
