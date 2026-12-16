"""Iteration 8: locked 100 blind 3-Act test seeds, run once. Paired vs the It-07 full stack (pure).

Arms: It-07 full (Combat v5 + It-07 macro, pure); It-08 full (Combat v5 + It-08 macro, pure);
It-08 full + reproducible search (config chosen on the 1000-run dev before this test).

  PYTHONHASHSEED=0 PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_final --search search_boss
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage6.protocol import load_stage6_seeds
from ..stage7_opt.eval_7b import eval_3act_run_arm
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from .it08_search_run import ARMS, COMBAT, eval_run_arm_procs

IT07_MACRO = ROOT / "experiments" / "stage7g_macro_package"
IT08_MACRO = ROOT / "experiments" / "it08_macro_package"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", default="search_elite_boss", choices=[k for k in ARMS if k != "pure"])
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0"
    seeds = load_stage6_seeds()["test"]
    arms = [("It-07 Full (Pure)", IT07_MACRO, None), ("It-08 Full (Pure)", IT08_MACRO, None),
            (f"It-08 Full + {args.search}", IT08_MACRO, args.search)]
    rows, base = {}, None
    for name, macro, cfg in arms:
        rep = eval_run_arm_procs(seeds, macro, cfg, args.workers)
        eps = rep.pop("episodes")
        a1 = np.array([float(e["act_index"] >= 1 or e["cleared"]) for e in eps])
        a2 = np.array([float(e["act_index"] >= 2 or e["cleared"]) for e in eps])
        v = np.array([float(e["cleared"]) for e in eps])
        if base is None:
            base = (a1, a2, v)
        rep.update({"a1_vs_it07": _paired_ci(a1 - base[0]), "a2_vs_it07": _paired_ci(a2 - base[1]),
                    "victory_vs_it07": _paired_ci(v - base[2]), "victory_seeds": [e["seed"] for e in eps if e["cleared"]]})
        rows[name] = rep
        f = lambda c: f"{c['mean']*100:+.0f}% [{c['ci95_low']*100:+.0f}, {c['ci95_high']*100:+.0f}]"
        print(f"[{name:28s}] A1={rep['act1_clear_rate']*100:.0f}% A2={rep['act2_clear_rate']*100:.0f}% V={rep['victories']} "
              f"flr={rep['avg_total_floor']:.2f} | dA1={f(rep['a1_vs_it07'])} dA2={f(rep['a2_vs_it07'])} dV={f(rep['victory_vs_it07'])} "
              f"| P95={rep['latency'].get('search_p95_ms', 0):.0f}ms", flush=True)
    out = ROOT / "experiments" / "it08_final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"n": len(seeds), "rows": rows}, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
