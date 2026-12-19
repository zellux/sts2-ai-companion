"""Resumable CPU search. Each gzip shard belongs to a single run seed."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
from pathlib import Path
import random
import time

import torch
from combat import Combat
from . import multistep as ms, search_corpus as sc
from .f7 import preflight

PER_RUN = dict(turn=5, fight=2, map=1)


def identity(i):
    split = ("test", "dev")[i % 10] if i % 10 < 2 else "train"
    return split, f"QMS1{split.upper()}{i}"


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def shard(out, i):
    split, seed = identity(i)
    return out / split / (seed + ".json.gz")


@torch.inference_mode()
def worker(job):
    i, request = job
    split, seed = identity(i)
    path = shard(sc.directory, i)
    start = time.monotonic()
    sc.checked = 0
    counts, tried, rows = Counter(), Counter(), []
    rng = random.Random(seed + "sample")
    with Combat() as engine:
        actions, roots, truncation = ms.harvest(engine, seed)
        # Replay only the real prefix. Search operates on independent clone arenas.
        selected = []
        for mode in request:
            candidates = list(roots[mode].values())
            rng.shuffle(candidates)
            if mode == "map":
                candidates.sort(key=lambda x: not 5 <= x[1]["act_floor"] <= 10)
            selected.extend((step, mode, root, p) for step, root, p in candidates[:PER_RUN[mode]])
        current = engine.run_reset(seed)
        cursor = 0
        for step, mode, root, p in sorted(selected):
            while cursor < step:
                sc.encoder.guard(current)
                sc.checked += 1
                current = engine.run_step(actions[cursor])
                cursor += 1
            if current != {k: v for k, v in root.items() if k != "_card_instances"}:
                raise ValueError((seed, step, "replay mismatch"))
            if mode == "map":
                engine.run_save("root")
            tried[mode] += 1
            row = ms.search(engine, mode, root, p, seed, step)
            if row:
                counts[mode] += 1
                rows.append(row)
    summary = dict(i=i, split=split, seed=seed, tried=tried, completed=counts,
                   confirmed=Counter(r["mode"] for r in rows if r["confirmed"]),
                   checked=sc.checked, errors=0, truncated=truncation,
                   seconds=round(time.monotonic()-start, 2))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=3) as f:
        json.dump(dict(summary=summary, actions=actions, rows=rows), f, separators=(",", ":"))
    tmp.replace(path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=900)
    args = parser.parse_args()
    out = args.out
    engine, contract = preflight()
    sha = sc.digest(args.weights.read_bytes())
    config = dict(engine=sc.digest(Path(engine).read_bytes()), protocol=contract, weights=sha,
                  discovery=ms.DISCOVERY, verify=ms.VERIFY, quota=ms.QUOTA,
                  sources={Path(p).name: sc.digest(Path(p).read_bytes())
                           for p in (__file__, ms.__file__, sc.__file__)})
    for split in ("train", "test", "dev"):
        (out / split).mkdir(parents=True, exist_ok=True)
    meta = out / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("collection settings changed")
    meta.write_text(json.dumps(config, indent=2))
    setup = engine, out, args.weights, sha
    sc.init(*setup)
    unique = {m: set() for m in ms.QUOTA}

    def add(i):
        data = read(shard(out, i))
        if data["summary"]["i"] != i or data["summary"]["errors"]:
            raise ValueError(i)
        for row in data["rows"]:
            unique[row["mode"]].add(row["fingerprint"])

    pending = []
    for i in range(args.limit):
        if shard(out, i).exists():
            add(i)
        else:
            pending.append(i)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=sc.init, initargs=setup) as pool:
        # Keep workers busy while retaining a bounded number of in-flight seeds.
        from concurrent.futures import wait, FIRST_COMPLETED
        jobs = {}
        seeds = iter(pending)
        while True:
            needed = [m for m, q in ms.QUOTA.items() if len(unique[m]) < q+5]
            while needed and len(jobs) < args.workers:
                i = next(seeds, None)
                if i is None:
                    break
                jobs[pool.submit(worker, (i, needed))] = i
            if not jobs:
                break
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in done:
                summary = job.result()
                add(jobs.pop(job))
                print(json.dumps(dict(summary, unique={k: len(v) for k,v in unique.items()})), flush=True)
    if any(len(unique[m]) < q for m, q in ms.QUOTA.items()):
        raise RuntimeError("increase seed limit to finish quotas")


if __name__ == "__main__":
    main()
