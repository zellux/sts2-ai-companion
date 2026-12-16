"""Iteration 9: locked 100 blind 3-Act test seeds, run once. Paired vs It-08 (Combat v5 + It-08 macro).

Arms:
  * It-08 Full (Pure): Combat v5 + It-08 macro, pure
  * It-09 Combat + It-08 Macro (Pure): frozen It-09 distilled combat + It-08 macro, pure
  * It-08 Full + Elite/Boss Search: Combat v5 + It-08 macro + reproducible Elite/Boss search
  * It-09 Combat + It-08 Macro + Elite/Boss Search: frozen It-09 combat + It-08 macro + Elite/Boss search

  PYTHONHASHSEED=0 PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_final
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage6.protocol import load_stage6_seeds
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from .it08_search_run import ARMS

IT08_COMBAT = ROOT / "experiments" / "stage7g_combat_package"
IT09_COMBAT = ROOT / "experiments" / "it09_combat_package"
IT08_MACRO = ROOT / "experiments" / "it08_macro_package"


def _chunk(args):
    chunk, combat, macro, arm = args
    from ..stage7_opt.eval_7b import eval_3act_run_arm
    return eval_3act_run_arm(chunk, combat, ARMS[arm] if arm else None, lambda: Cycle5OnnxMacroPolicy(macro), num_workers=1)


def eval_run_arm_procs(seeds, combat: Path, macro: Path, arm: str | None, workers: int):
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_chunk, [(seeds[k::workers], combat, macro, arm) for k in range(workers) if seeds[k::workers]]))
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
        "avg_deck_size": float(np.mean([e.get("final_deck_size", 0) for e in eps])),
        "avg_relics": float(np.mean([e.get("final_relics", 0) for e in eps])),
        "latency": {"search_p95_ms": float(max(lat)) if lat else 0.0},
        "episodes": eps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--combat", type=Path, default=IT09_COMBAT)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "it09_final" / "report.json")
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0 for reproducible search seeds"
    seeds = load_stage6_seeds()["test"]
    arms = [
        ("It-08 Full (Pure)", IT08_COMBAT, IT08_MACRO, None),
        ("It-09 Combat + It-08 Macro (Pure)", args.combat, IT08_MACRO, None),
        ("It-08 Full + Elite/Boss Search", IT08_COMBAT, IT08_MACRO, "search_elite_boss"),
        ("It-09 Combat + It-08 Macro + Elite/Boss Search", args.combat, IT08_MACRO, "search_elite_boss"),
    ]
    rows, base_pure, base_srch = {}, None, None
    for name, combat, macro, cfg in arms:
        rep = eval_run_arm_procs(seeds, combat, macro, cfg, args.workers)
        eps = rep.pop("episodes")
        a1 = np.array([float(e["act_index"] >= 1 or e["cleared"]) for e in eps])
        a2 = np.array([float(e["act_index"] >= 2 or e["cleared"]) for e in eps])
        v = np.array([float(e["cleared"]) for e in eps])
        if cfg is None:
            if base_pure is None:
                base_pure = (a1, a2, v)
            ref = base_pure
            ref_key = "vs_it08_pure"
        else:
            if base_srch is None:
                base_srch = (a1, a2, v)
            ref = base_srch
            ref_key = "vs_it08_search"
        rep[ref_key] = {
            "a1": _paired_ci(a1 - ref[0]),
            "a2": _paired_ci(a2 - ref[1]),
            "victory": _paired_ci(v - ref[2]),
        }
        rep["victory_seeds"] = [e["seed"] for e in eps if e["cleared"]]
        rows[name] = rep
        fmt = lambda c: f"{c['mean']*100:+.0f}% [{c['ci95_low']*100:+.0f},{c['ci95_high']*100:+.0f}]"
        print(
            f"[{name:46s}] A1={rep['act1_clear_rate']*100:.0f}% A2={rep['act2_clear_rate']*100:.0f}% "
            f"V={rep['victories']} flr={rep['avg_total_floor']:.2f} "
            f"| dA2={fmt(rep[ref_key]['a2'])} dV={fmt(rep[ref_key]['victory'])} "
            f"| P95={rep['latency']['search_p95_ms']:.0f}ms",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"n": len(seeds), "combat_pkg": str(args.combat.relative_to(ROOT)), "rows": rows}, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
