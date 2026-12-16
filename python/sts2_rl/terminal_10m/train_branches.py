"""Bounded arms D and E. Mix fresh full games with current-policy continuations."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
from time import perf_counter

import torch

from combat import Combat
from . import checkpoint
from .branches import Entry, collect
from .curve import render, write
from .env import TrainingSeeds
from .evaluate_boss import sha256
from .learning import TrainingBatch, update
from .model import RunTransformer
from .observation import RunEncoder
from .overnight import SETTINGS, START, evaluate
from .success_replay import WinPath, summarize_groups
from .train import collection_summary, vram

CONFIG = dict(SETTINGS, groups=32, draws=4, target_kl=0.01, entropy_coef=0.0, start=START)


def run(out: Path, initial: Path, rounds: int, *, success_replay: bool = False) -> None:
    config = dict(CONFIG, success_replay=True) if success_replay else CONFIG
    torch.set_num_threads(1)
    size = CONFIG["episodes_per_update"]
    split = TrainingSeeds()
    split.at(START + size * rounds - 1)
    manifest = dict(config=config, initial=str(initial), sha256=sha256(initial))
    state_file = out / "state.json"
    state = dict(manifest=manifest, batches=[], points=[], path=str(initial))
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["manifest"] != manifest:
            raise ValueError("different branch experiment")
    batches, points = state["batches"], state["points"]
    history = []
    for row in batches:
        archive = out / row["archive"]
        if sha256(archive) != row["archive_sha256"]:
            raise ValueError("branch archive changed")
        records = json.loads(archive.read_text())
        if success_replay:
            paths = [WinPath(**e) for e in records]
            if (len(paths) != row["wins"] or len({e.offset for e in paths}) != len(paths)
                    or any(e.source_round != row["round"] or not row["first"] <= e.offset < row["first"] + size
                           or len(e.actions) != len(e.fingerprints) for e in paths)):
                raise ValueError("invalid success archive")
            history.extend(paths)
        else:
            history.extend(Entry(**e) for e in records)

    def publish(status):
        write(state_file, json.dumps(state, allow_nan=False))
        render(out, status, batches, points, 0.0)
        print(datetime.now().isoformat(timespec="seconds"), status, len(batches), flush=True)

    device = torch.device("cuda")
    encoder = RunEncoder()
    model = RunTransformer(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    frozen = RunTransformer(encoder).to(device).requires_grad_(False).eval()
    checkpoint.load_weights(initial, frozen)
    cursor, updates, settings = checkpoint.load(Path(state["path"]), model, optimizer, device)
    if batches:
        if cursor != START + size * len(batches) or settings != config:
            raise ValueError("branch checkpoint mismatch")
    elif cursor > START:
        raise ValueError("initial checkpoint overlaps training seeds")
    for group in optimizer.param_groups:
        group["lr"] = CONFIG["ppo_learning_rate"]
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(CONFIG["rollout_workers"])]
        while True:
            step = len(batches)
            games = step * size
            if (out / "STOP").exists():
                publish("暂停")
                return
            scheduled = step in (0, 1, 2, rounds) or step % 4 == 0
            if scheduled and (not points or points[-1]["round"] != step):
                publish("开发集评估中")
                # Use nine draws per map at every fourth checkpoint.
                point = evaluate(out, Path(state["path"]), step, games, 1024 if step % 4 == 0 else 256)
                point["size"] = size
                points.append(point)
                publish(f"开发集通关 {point['wins']}/180，扩展 {point['expanded_wins']}/{point['expanded_attempts']}")
            if step >= rounds:
                publish("完成")
                return
            if shutil.disk_usage(out).free < 4 * 1024**3:
                raise RuntimeError("less than 4 GiB disk space available")
            step += 1
            publish(f"第 {step} 轮整局和分叉采集中")
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            runs, forks, fresh, selected, sources = collect(
                engines, encoder, model, device, first=START + games, size=size, step=step,
                history=history, groups=CONFIG["groups"], draws=CONFIG["draws"], max_steps=CONFIG["max_steps"],
                success_replay=success_replay)
            elapsed = perf_counter() - start
            summary = collection_summary(runs, elapsed)
            branches = collection_summary(forks, elapsed)
            groups = [forks[i::len(selected)] for i in range(len(selected))]
            mixed = sum(any(e.end.reward for e in group) and
                        any(e.end.terminated and not e.end.reward for e in group) for group in groups)
            replay_steps = sum(len(e.prefix) for e in selected) * CONFIG["draws"]
            branch_steps = branches["combat_decisions"] + branches["macro_decisions"]
            summary["decisions_per_s"] += branch_steps / elapsed
            archive = out / f"entries-{step:03d}.json"
            write(archive, json.dumps([asdict(e) for e in fresh]))
            report = dict(full=summary.pop("episodes"), forks=branches["episodes"],
                          starts=[dict(offset=e.offset, source_round=e.source_round, depth=len(e.prefix))
                                  for e in selected])
            extra = {}
            if success_replay:
                for item, source in zip(report["starts"], sources, strict=True):
                    item["source"] = source
                extra = dict(sources=summarize_groups(selected, sources, groups),
                             pool_size=len(history) + len(fresh), fallback_groups=sources.count("fallback"),
                             verification_steps=sum(len(e.actions) for e in fresh))
            write(out / f"runs-{step:03d}.json", json.dumps(report))
            history.extend(fresh)
            data = TrainingBatch.build(runs + forks, ppo=True)
            del runs, forks, groups
            publish(f"第 {step} 轮更新中")
            metrics = update(model, optimizer, data, device, batch_size=CONFIG["batch_size"],
                             epochs=CONFIG["ppo_epochs"], ppo=True, entropy_coef=0.0,
                             target_kl=CONFIG["target_kl"], reference=frozen)
            del data
            updates += 1
            path = out / f"tier-{step:03d}.pt"
            checkpoint.save(path, model, optimizer, device, next_seed=START + games + size,
                            updates=updates, settings=config)
            batches.append(dict(round=step, first=START + games, size=size, games=games + size,
                                seconds=perf_counter() - start, archive=archive.name, archive_sha256=sha256(archive),
                                review_groups=sum(e.source_round < step for e in selected), mixed_groups=mixed,
                                groups=len(selected), forks=len(report["forks"]), fork_wins=branches["wins"],
                                fork_truncations=branches["truncations"], fork_steps=branch_steps,
                                replay_steps=replay_steps, **extra, **summary, **metrics, **vram(device)))
            state["path"] = str(path)
            publish(f"第 {step} 轮已保存")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--success-replay", action="store_true", help="sample half the starts from self-won games")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.initial, args.rounds, success_replay=args.success_replay)


if __name__ == "__main__":
    main()
