"""Iteration 8: causal value of buying shop relics (forced counterfactuals over whole runs).

At the first decision of each shop visit, for every affordable relic r, replay the run (It-07 policies,
deterministic) but buy r there, then let the macro continue (it may still remove a card or buy more).
Compares to the model's own run on the same prefix. Outcome = acts cleared (0..3, victory = 3).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_relic_shop --n 400
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
MACRO = ROOT / "experiments" / "stage7g_macro_package"


def _play(eng, cp, mp, seed, force_visit=None, force_relic=None):
    st = eng.run_reset(seed)
    mp.reset_episode()
    visits, last_floor = [], None
    for _ in range(4000):
        ph = st["phase"]
        if ph in ("victory", "game_over", "stopped"):
            break
        if ph == "combat":
            c = st["combat"]
            if not c.get("actions"):
                break
            st = eng.run_step(cp.act(c))
            continue
        acts = st.get("actions") or []
        if not acts:
            break
        i = mp.act(st)
        if ph == "shop" and st["total_floor"] != last_floor:
            last_floor = st["total_floor"]
            gold = int(st.get("gold", 0))
            aff = {a.get("kind"): j for j, a in enumerate(acts)
                   if a.get("type") == "buy_relic" and a.get("price") is not None and a["price"] <= gold}
            visits.append({"act": int(st["act_index"]), "floor": int(st["total_floor"]), "gold": gold,
                           "affordable": sorted(aff), "model_first": acts[i].get("type"),
                           "model_relic": acts[i].get("kind") if acts[i].get("type") == "buy_relic" else None})
            if force_visit == len(visits) - 1 and force_relic in aff:
                i = aff[force_relic]
        st = eng.run_step(i)
    won = st.get("phase") == "victory"
    return (3 if won else min(int(st.get("act_index", 0)), 2)), visits


def _work(seeds):
    from combat import Combat

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    out = []
    with Combat() as eng:
        for s in seeds:
            base, visits = _play(eng, cp, mp, s)
            rec = {"seed": s, "base": base, "visits": []}
            for v_i, v in enumerate(visits):
                res = {}
                for r in v["affordable"]:
                    res[r] = base if v["model_relic"] == r else _play(eng, cp, mp, s, v_i, r)[0]
                rec["visits"].append({**v, "forced": res})
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--prefix", default="S8RELS")
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    with ThreadPoolExecutor(args.workers) as ex:
        runs = [r for part in ex.map(_work, [seeds[k::args.workers] for k in range(args.workers)]) for r in part]
    d = collections.defaultdict(list)
    for r in runs:
        for v in r["visits"]:
            for rel, o in v["forced"].items():
                d[rel].append(o - r["base"])
    table = {k: {"n": len(v), **_paired_ci(np.array(v, dtype=float))} for k, v in d.items() if len(v) >= 8}
    allv = [x for v in d.values() for x in v]
    print("any affordable relic vs model:", {k: round(v, 4) for k, v in _paired_ci(np.array(allv, float)).items()})
    ranked = sorted(table.items(), key=lambda kv: -kv[1]["mean"])
    fmt = lambda kv: (kv[0], kv[1]["n"], round(kv[1]["mean"], 3), round(kv[1]["ci95_low"], 3), round(kv[1]["ci95_high"], 3))
    print("top:", [fmt(x) for x in ranked[:20]])
    print("bottom:", [fmt(x) for x in ranked[-10:]])
    out = ROOT / "experiments" / "it08_diag" / f"relic_force_shop_{args.n}.json"
    out.write_text(json.dumps({"n": args.n, "runs": runs, "relic_vs_model": table}))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
