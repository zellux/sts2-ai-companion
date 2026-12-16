"""Iteration 8 step 2: reproducible search inside whole runs, with the It-08 macro.

Arms (same fresh seeds, paired): pure Combat v5; search in Boss rooms only; search in Elite + Boss rooms.
Search has no wall-clock budget (budget_ms = inf) so every decision depends only on the state and the
seed: run with PYTHONHASHSEED=0 because eval_3act_run_arm seeds the search from hash(run seed).

  PYTHONHASHSEED=0 PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_search_run --n 1000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage7_opt.eval_7b import eval_3act_run_arm
from ..stage7_opt.infoset_search import SearchConfig
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
MACRO = ROOT / "experiments" / "it08_macro_package"
OUT = ROOT / "experiments" / "it08_search_run"

ARMS = {
    "pure": None,
    "search_boss": SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=math.inf, conf_thresh=0.90,
                                hp_penalty_coef=0.0, only_rooms=frozenset({"Boss"})),
    "search_elite_boss": SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=math.inf, conf_thresh=0.90,
                                      hp_penalty_coef=0.35, only_rooms=frozenset({"Elite", "Boss"})),
}


def _chunk(args):
    chunk, macro, arm = args
    from ..stage7_opt.eval_7b import eval_3act_run_arm as _ev
    return _ev(chunk, COMBAT, ARMS[arm] if arm else None, lambda: Cycle5OnnxMacroPolicy(macro), num_workers=1)


def eval_run_arm_procs(seeds, macro, arm, workers):
    """Same as eval_3act_run_arm but one process per worker: search is Python-heavy and threads serialize
    on the GIL (42 search runs: 29.9 s with 14 threads vs 9.9 s with 14 processes)."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_chunk, [(seeds[k::workers], macro, arm) for k in range(workers) if seeds[k::workers]]))
    by = {e["seed"]: e for p in parts for e in p["episodes"]}
    eps = [by[s] for s in seeds]
    n = len(eps)
    lat = [p.get("latency", {}).get("search_p95_ms", 0.0) for p in parts]
    return {
        "n": n,
        "act1_clear_rate": sum(e["act_index"] >= 1 or e["cleared"] for e in eps) / n,
        "act2_clear_rate": sum(e["act_index"] >= 2 or e["cleared"] for e in eps) / n,
        "victory_rate": sum(e["cleared"] for e in eps) / n,
        "victories": sum(e["cleared"] for e in eps),
        "avg_total_floor": float(np.mean([e["total_floor"] for e in eps])),
        "latency": {"search_p95_ms": float(max(lat)) if lat else 0.0},
        "episodes": eps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--prefix", default="S8SRCH")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0 for reproducible search seeds"
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    rows, base = {}, None
    for name in args.arms:
        t0 = time.perf_counter()
        rep = eval_run_arm_procs(seeds, MACRO, None if name == "pure" else name, args.workers)
        eps = rep.pop("episodes")
        a2 = np.array([float(e["act_index"] >= 2 or e["cleared"]) for e in eps])
        v = np.array([float(e["cleared"]) for e in eps])
        if base is None:
            base = (a2, v)
        rep["a2_vs_pure"] = _paired_ci(a2 - base[0])
        rep["victory_vs_pure"] = _paired_ci(v - base[1])
        rep["victory_seeds"] = [e["seed"] for e in eps if e["cleared"]]
        rep["wall_s"] = time.perf_counter() - t0
        rows[name] = rep
        lat = rep.get("latency", {})
        print(f"[{name:18s}] A1={rep['act1_clear_rate']*100:5.1f}% A2={rep['act2_clear_rate']*100:5.1f}% "
              f"V={rep['victories']} ({rep['victory_rate']*100:.1f}%) | dA2={rep['a2_vs_pure']['mean']*100:+.1f}% "
              f"[{rep['a2_vs_pure']['ci95_low']*100:+.1f},{rep['a2_vs_pure']['ci95_high']*100:+.1f}] "
              f"dV={rep['victory_vs_pure']['mean']*100:+.1f}% [{rep['victory_vs_pure']['ci95_low']*100:+.1f},"
              f"{rep['victory_vs_pure']['ci95_high']*100:+.1f}] | searchP95={lat.get('search_p95_ms', 0):.0f}ms "
              f"[{rep['wall_s']:.0f}s]", flush=True)
        (OUT / f"report_{args.prefix}_{args.n}.json").write_text(json.dumps({"n": args.n, "macro": str(MACRO.relative_to(ROOT)), "rows": rows}, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
