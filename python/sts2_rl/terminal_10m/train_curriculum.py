"""From-scratch PPO on one automatically selected binary objective per round."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
from statistics import median_low
from time import perf_counter

import torch

from combat import Combat
from . import checkpoint
from .curriculum import CurriculumEnv, FIRST_FIGHT, next_target, training_prefix
from .curve import write
from .env import TrainingSeeds
from .learning import TrainingBatch, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder
from .train import collection_summary, vram

CONFIG = dict(arm="F", init_seed=42, first_offset=12256, size=256, workers=32, max_steps=2500,
              learning_rate=5e-6, batch_size=64, epochs=1, entropy_coef=0.0, target_kl=0.01)


def run(out: Path, rounds: int):
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG["init_seed"])
    split = TrainingSeeds()
    first, size = CONFIG["first_offset"], CONFIG["size"]
    split.at(first + rounds * size - 1)
    device = torch.device("cuda")
    encoder = RunEncoder()
    model = RunTransformer(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    state_file = out / "state.json"
    state = dict(config=CONFIG, parameters=sum(p.numel() for p in model.parameters()),
                 batches=[], victory_floor=None, path=str(out / "initial.pt"), target=FIRST_FIGHT)
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["config"] != CONFIG:
            raise ValueError("different curriculum settings")
        cursor, updates, saved = checkpoint.load(Path(state["path"]), model, optimizer, device)
        if (updates != len(state["batches"]) or cursor != first + updates * size
                or saved != dict(CONFIG, next_target=state["target"], victory_floor=state["victory_floor"])):
            raise ValueError("curriculum checkpoint mismatch")
    else:
        checkpoint.save(out / "initial.pt", model, optimizer, device, next_seed=first, updates=0,
                        settings=dict(CONFIG, next_target=FIRST_FIGHT, victory_floor=None))
    batches = state["batches"]

    def publish(status):
        now = datetime.now().isoformat(timespec="seconds")
        write(state_file, json.dumps(state, allow_nan=False))
        chart = dict(status=status, updated=now, training=batches, dev=[], target=state["target"])
        write(out / "curve.json", json.dumps(chart, allow_nan=False))
        template = Path(__file__).with_name("curriculum.html").read_text()
        write(out / "index.html", template.replace("__DATA__", json.dumps(chart)))
        print(now, status, len(batches), flush=True)

    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(CONFIG["workers"])]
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
            records = {}
            envs = [CurriculumEnv(e, CONFIG["max_steps"], target, records) for e in engines]
            publish(f"第 {step} 轮自然对局中")
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            runs = policy_episodes(envs, encoder, seeds, model, device)
            summary = collection_summary(runs, perf_counter() - start)
            progress = [records[s] for s in seeds]
            prefixes = [training_prefix(r, p) for r, p in zip(runs, progress, strict=True)]
            rows = summary.pop("episodes")
            for row, p, prefix in zip(rows, progress, prefixes, strict=True):
                row.update(asdict(p), target=target, prefix_steps=len(prefix.choices),
                           goal_reward=int(p.hit is not None))
            write(out / f"runs-{step:03d}.json", json.dumps(rows, allow_nan=False))
            data = TrainingBatch.build(prefixes, ppo=True)
            del runs, prefixes
            publish(f"第 {step} 轮更新中")
            metrics = update(model, optimizer, data, device, batch_size=CONFIG["batch_size"],
                             epochs=CONFIG["epochs"], ppo=True, entropy_coef=CONFIG["entropy_coef"],
                             target_kl=CONFIG["target_kl"])
            del data
            ceiling = min((p.victory_floor for p in progress if p.victory_floor is not None),
                          default=state["victory_floor"])
            if state["victory_floor"] is not None:
                ceiling = min(state["victory_floor"], ceiling)
            following = next_target(progress, ceiling)
            path = out / f"tier-{step:03d}.pt"
            checkpoint.save(path, model, optimizer, device, next_seed=offset + size, updates=step,
                            settings=dict(CONFIG, next_target=following, victory_floor=ceiling))
            batches.append(dict(round=step, first=offset, games=step * size, size=size,
                                target=target, next_target=following, hits=sum(p.hit is not None for p in progress),
                                first_wins=sum(p.first_win is not None for p in progress),
                                median_reached=median_low(p.reached for p in progress),
                                median_cleared=median_low(p.cleared for p in progress),
                                mean_cleared=sum(p.cleared for p in progress) / size,
                                boss_arrivals=[sum(a in p.arrivals for p in progress) for a in (1, 2, 3)],
                                boss_passes=[sum(a in p.passes for p in progress) for a in (1, 2, 3)],
                                seconds=perf_counter() - start, **summary, **metrics, **vram(device)))
            state.update(target=following, victory_floor=ceiling, path=str(path))
            publish(f"第 {step} 轮已保存")
            print(json.dumps(batches[-1]), flush=True)
    publish("完成")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.rounds)


if __name__ == "__main__":
    main()
