"""Iteration 11: check that the current macro-search code reproduces logged search data.

Re-plays the first --runs seeds of one stored shard of an it11_search_data directory with the current
code (batched rollouts / Rust features by default, or --sequential / --json-features) and compares every
logged decision (observation tensors, candidates, Q, SE, policy pick, search pick, flags) and every run
outcome with the stored shard. Use it to verify that data collected with older code paths, or on another
machine, is consistent with what the current code produces.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_search_parity --data experiments/it11_data/search_v2 --shard 0 --runs 6
"""
from __future__ import annotations

import argparse
import json
import socket
import tempfile
import time
from pathlib import Path

import numpy as np

from .it11_search_data import _worker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--shards", type=int, default=56, help="shard count used when the data was collected")
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--json-features", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    conf = json.loads((args.data / "config.json").read_text())
    macro = conf.pop("macro", None) or str(Path(__file__).resolve().parents[3] / "experiments" / "it10_macro_package")
    n, prefix = conf.pop("n"), conf.pop("prefix")
    cfg = {**conf, "batched": not args.sequential, "fast_features": not args.json_features}
    seeds = [f"{prefix}{i}" for i in range(n)][args.shard::args.shards][: args.runs]

    ref = np.load(args.data / f"shard_{args.shard}.npz")
    ref_runs = json.loads((args.data / f"runs_{args.shard}.json").read_text())[: args.runs]
    with tempfile.TemporaryDirectory() as td:
        t0 = time.time()
        _worker((args.shard, seeds, cfg, Path(td), macro))
        secs = time.time() - t0
        new = dict(np.load(Path(td) / f"shard_{args.shard}.npz"))
        new_runs = json.loads((Path(td) / f"runs_{args.shard}.json").read_text())

    keep = ref["run"] < args.runs
    rep = {"host": socket.gethostname(), "data": str(args.data), "shard": args.shard, "seeds": seeds, "cfg": cfg,
           "secs": secs, "runs_equal": new_runs == ref_runs, "n_ref": int(keep.sum()), "n_new": int(len(new["run"])),
           "fields": {}}
    for k in ref.files:
        a, b = ref[k][keep], new[k]
        if a.shape != b.shape:
            rep["fields"][k] = {"equal": False, "shape_ref": list(a.shape), "shape_new": list(b.shape)}
            continue
        if a.dtype.kind == "f":
            eq = bool(np.array_equal(a, b, equal_nan=True))
            diff = float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
            rep["fields"][k] = {"equal": eq, "max_abs_diff": diff}
        else:
            rep["fields"][k] = {"equal": bool(np.array_equal(a, b))}
    rep["all_equal"] = rep["runs_equal"] and all(v["equal"] for v in rep["fields"].values())
    print(json.dumps({k: v for k, v in rep.items() if k != "seeds"}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
