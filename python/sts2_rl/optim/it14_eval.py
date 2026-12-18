"""Paired DEV curves, action diversity on fixed observations, and online search gains."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..eval import _paired_ci
from ..protocol import ROOT
from .it11_search_data import PHASES
from .it13_eval import play
from .it13_kl import validation


def compare(a, b):
    delta = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    return dict(**_paired_ci(delta), gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))


def games(pool, packages, seeds):
    jobs = [(packages, seeds[i:i + 40]) for i in range(0, len(seeds), 40)]
    rows = {}
    for batch in pool.map(play, jobs):
        rows.update(batch)
        if len(rows) % 1000 == 0:
            print(len(rows), "paired seeds", flush=True)
    return [rows[s] for s in seeds]


def diversity(packages):
    # Use the same validation states every round to avoid survivor bias.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sessions = [ort.InferenceSession(str(p / "model.onnx"), opts, providers=["CPUExecutionProvider"])
                for p in packages]
    batches = []
    for inputs, phase, _, _ in validation(ROOT / "experiments/it13_data/explore"):
        preds = []
        for session in sessions:
            prob, = session.run(["probs"], inputs)
            entropy = -(prob * np.log(np.maximum(prob, 1e-30))).sum(1)
            preds.extend([prob.argmax(1), entropy])
        batches.append(np.stack([phase, *preds]))
    data = np.concatenate(batches, axis=1)
    stats = []
    for j in range(3):
        old, new = 1 + 2*j, 7 + 2*j
        changed = data[old] != data[new]
        stats.append(dict(n=len(changed), changed=int(changed.sum()),
                          entropy_before=float(data[old+1].mean()), entropy_after=float(data[new+1].mean()),
                          by_phase={key: int((changed & (data[0] == i)).sum()) for i, key in enumerate(PHASES)}))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", type=Path, nargs=3, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    arms = "bfh"
    packages = [p / "pkg" for p in args.parents + [args.out / k for k in arms]]
    report = dict(n=args.n, prefix="S12DEV", arms={}, pairs={})
    dev = [f"S12DEV{i}" for i in range(args.n)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = games(pool, packages, dev)
        wins = np.array([[r[0] for r in row] for row in rows]).T
        histories = []
        for arm in arms:
            folder = args.out / arm / "data"
            cfg = json.loads((folder / "config.json").read_text())
            runs = {r["seed"]: r for path in folder.glob("runs_*.json") for r in json.loads(path.read_text())}
            if len(runs) != cfg["n"]:
                raise ValueError("Incomplete collection")
            histories.append(runs)
        seeds = sorted(histories[0])
        baseline = games(pool, packages[:3], seeds)
    stats = diversity(packages)
    for j, arm in enumerate(arms):
        counts = Counter()
        for row in rows:
            counts.update(row[j+3][1])
        runs = [histories[j][s] for s in seeds]
        searched = [int(r["victory"]) for r in runs]
        plain = [row[j][0] for row in baseline]
        decisions = candidates = overrides = 0
        for path in (args.out / arm / "data").glob("shard_*.npz"):
            with np.load(path) as data:
                decisions += len(data["choice"])
                candidates += int((data["cand"] >= 0).sum())
                overrides += int((data["choice"] != data["pol"]).sum())
        report["arms"][arm] = dict(
            parent_wins=int(wins[j].sum()), wins=int(wins[j+3].sum()),
            rate=float(wins[j+3].mean()), change=compare(wins[j+3], wins[j]),
            timeouts=counts.pop("timeouts", 0), act1_removals=dict(counts), diversity=stats[j],
            search=dict(wins=sum(searched), plain_wins=sum(plain), gain=compare(searched, plain),
                        timeouts=sum(r["timeout"] for r in runs),
                        plain_timeouts=sum(row[j][1].get("timeouts", 0) for row in baseline),
                        decisions=decisions, candidates=candidates, overrides=overrides))
        if j:
            report["pairs"][arm + "_minus_b"] = compare(wins[j+3], wins[3])
    path = args.out / "paired.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(path)
    print({k: v["rate"] for k, v in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
