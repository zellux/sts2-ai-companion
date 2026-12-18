"""Iteration 11: locked 100 blind 3-Act test seeds, run once. It-11 macro (search-distilled, round 5) vs the
It-10 macro, both on It-09 combat.

Arms (paired on the same seeds):
  * It-09 Combat + It-10 Macro (Pure)                  - the It-10 frozen stack (must reproduce It-10's row)
  * It-09 Combat + It-11 Macro (Pure)
  * It-09 Combat + It-10 Macro + Elite/Boss Search
  * It-09 Combat + It-11 Macro + Elite/Boss Search

  PYTHONHASHSEED=0 PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_final --macro experiments/it11_macro_package
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage6.protocol import load_stage6_seeds
from .it09_final import IT09_COMBAT, eval_run_arm_procs

IT10_MACRO = ROOT / "experiments" / "it10_macro_package"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--macro", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "it11_final" / "report.json")
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0 for reproducible search seeds"
    seeds = load_stage6_seeds()["test"]
    macro = ROOT / args.macro if not args.macro.is_absolute() else args.macro
    arms = [
        ("It-09 Combat + It-10 Macro (Pure)", IT10_MACRO, None),
        ("It-09 Combat + It-11 Macro (Pure)", macro, None),
        ("It-09 Combat + It-10 Macro + Elite/Boss Search", IT10_MACRO, "search_elite_boss"),
        ("It-09 Combat + It-11 Macro + Elite/Boss Search", macro, "search_elite_boss"),
    ]
    rows, base = {}, {}
    for name, mac, cfg in arms:
        rep = eval_run_arm_procs(seeds, IT09_COMBAT, mac, cfg, args.workers)
        eps = rep.pop("episodes")
        cur = (np.array([float(e["act_index"] >= 1 or e["cleared"]) for e in eps]),
               np.array([float(e["act_index"] >= 2 or e["cleared"]) for e in eps]),
               np.array([float(e["cleared"]) for e in eps]))
        if cfg not in base:
            base[cfg] = cur
        ref = base[cfg]
        rep["vs_it10_macro"] = {k: _paired_ci(c - r) for k, c, r in zip(("a1", "a2", "victory"), cur, ref)}
        rep["victory_seeds"] = [e["seed"] for e in eps if e["cleared"]]
        rows[name] = rep
        fmt = lambda c: f"{c['mean']*100:+.0f}% [{c['ci95_low']*100:+.0f},{c['ci95_high']*100:+.0f}]"  # noqa: E731
        print(f"[{name:46s}] A1={rep['act1_clear_rate']*100:.0f}% A2={rep['act2_clear_rate']*100:.0f}% "
              f"V={rep['victories']} flr={rep['avg_total_floor']:.2f} deck={rep['avg_deck_size']:.2f} relics={rep['avg_relics']:.2f} "
              f"| dA2={fmt(rep['vs_it10_macro']['a2'])} dV={fmt(rep['vs_it10_macro']['victory'])} "
              f"| P95={rep['latency']['search_p95_ms']:.0f}ms", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"n": len(seeds), "macro_pkg": str(macro.relative_to(ROOT)), "rows": rows},
                                   indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
