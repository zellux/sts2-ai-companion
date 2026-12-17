"""Iteration 10: is Demon Form worth taking now (It-09 combat)? Whole-run forced pick, by act of the offer.

The Act 3 Boss potential values Demon Form highest (+12-15% Act 3 Boss win per copy), but every macro gives it
~1% probability when offered, so PPO never tries it. It-08 measured the forced pick with Combat v5 at only
+0.6% victories over 3000 runs (hallway HP cost cancelled most of the Boss gain). This repeats the test with
the frozen It-09 combat and the It-08 macro, forcing the pick (card reward or affordable shop buy) only while
the deck has no Demon Form yet, and only for offers in the given acts:

  model        - It-08 macro as is
  force_a1 / force_a2 / force_a3 / force_any - take the first Demon Form offered in that act (any act)

Arms share seeds; runs where no offer was forced are identical to the model run, so the effect per treated
run = paired total difference / number of treated runs (reported with a bootstrap CI over treated runs).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_force_demonform --n 3000
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "it09_combat_package"
MACRO = ROOT / "experiments" / "it08_macro_package"
ARMS = {"model": None, "force_a1": {0}, "force_a2": {1}, "force_a3": {2}, "force_any": {0, 1, 2}}


def _play(args):
    arm, seeds, card = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    acts_on = ARMS[arm]
    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    out = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s)
            mp.reset_episode()
            forced, a3_boss = None, False
            for _ in range(4000):
                ph = st["phase"]
                if ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    c = st["combat"]
                    if not c.get("actions"):
                        break
                    if int(st.get("act_index", 0)) == 2 and str(c.get("encounter", "")).endswith("_BOSS"):
                        a3_boss = True
                    st = eng.run_step(cp.act(c))
                    continue
                acts = st.get("actions") or []
                if not acts:
                    break
                i = mp.act(st)
                act = int(st.get("act_index", 0))
                if acts_on and act in acts_on and not any(d.get("kind") == card for d in st.get("deck", [])):
                    for j, a in enumerate(acts):
                        if a.get("type") not in ("pick_card", "buy_card") or (a.get("card") or {}).get("kind") != card:
                            continue
                        price = a.get("price") or a.get("cost") or 0
                        if a.get("type") == "buy_card" and price > (st.get("gold") or 0):
                            continue
                        if i != j:
                            forced = forced or {"act": act, "floor": st.get("total_floor"), "type": a.get("type")}
                        i = j
                        break
                st = eng.run_step(i)
            act = int(st.get("act_index", 0))
            won = st.get("phase") == "victory"
            out.append({"seed": s, "victory": won, "a2": won or act >= 2, "a3_boss": won or a3_boss,
                        "floor": st.get("total_floor") or 0, "forced": forced})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--prefix", default="S10DF")
    ap.add_argument("--card", default="DemonForm")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/it10_diag/force_demonform_it09.json")
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    jobs = [(arm, seeds[k::args.workers * 2], args.card) for arm in ARMS for k in range(args.workers * 2)]
    with ProcessPoolExecutor(args.workers) as ex:
        parts = list(ex.map(_play, jobs))
    res = {arm: {} for arm in ARMS}
    for (arm, _, _), part in zip(jobs, parts):
        for r in part:
            res[arm][r["seed"]] = r
    base = [res["model"][s] for s in seeds]
    rep = {"n": args.n, "card": args.card, "arms": {}}
    for arm in ARMS:
        eps = [res[arm][s] for s in seeds]
        row = {m: float(np.mean([e[m] for e in eps])) for m in ("victory", "a2", "a3_boss")}
        row["floor"] = float(np.mean([e["floor"] for e in eps]))
        if arm != "model":
            treated = [k for k, e in enumerate(eps) if e["forced"]]
            row["treated"] = len(treated)
            for m in ("victory", "a2", "a3_boss"):
                d = np.array([float(eps[k][m]) - float(base[k][m]) for k in range(len(seeds))])
                row[f"{m}_vs_model"] = _paired_ci(d)
                if treated:
                    row[f"{m}_per_treated"] = _paired_ci(d[treated])
        rep["arms"][arm] = row
        msg = f"[{arm:9s}] V={row['victory']*100:5.2f}% A2={row['a2']*100:5.1f}% A3B={row['a3_boss']*100:5.1f}% flr={row['floor']:.2f}"
        if arm != "model":
            dv, pt = row["victory_vs_model"], row.get("victory_per_treated")
            msg += (f" | treated={row['treated']} dV={dv['mean']*100:+.2f}% [{dv['ci95_low']*100:+.2f},{dv['ci95_high']*100:+.2f}]"
                    + (f" per-treated dV={pt['mean']*100:+.1f}% [{pt['ci95_low']*100:+.1f},{pt['ci95_high']*100:+.1f}]"
                       f" dA2={row['a2_per_treated']['mean']*100:+.1f}%" if pt else ""))
        print(msg, flush=True)
    args.out.write_text(json.dumps(rep, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
