"""Iteration 8: per-run view of the forced Demon Form pick (which runs took it, in which act, outcome).

Plays the same S8RUN seeds twice (It-07 macro, and with ForcePickMacro), recording per seed the act
reached / victory and the act in which Demon Form was taken in the forced arm.
"""
from __future__ import annotations

import collections
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from combat import Combat
from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from .it08_crab import IT07_COMBAT, IT07_MACRO
from .it08_force_pick import ForcePickMacro


def play(seed, cp, mp):
    taken_act = None
    with Combat() as eng:
        st = eng.run_reset(seed)
        mp.reset_episode()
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
            a = acts[i]
            if taken_act is None and a.get("type") in ("pick_card", "buy_card") and (a.get("card") or {}).get("kind") == "DemonForm":
                taken_act = int(st["act_index"])
            st = eng.run_step(i)
    return {"seed": seed, "act_index": int(st.get("act_index", 0)), "victory": st["phase"] == "victory", "taken_act": taken_act}


def main(n=3000, workers=14):
    seeds = [f"S8RUN{i}" for i in range(n)]

    def w(chunk):
        cp = Stage2OnnxCombatPolicy(package_dir=IT07_COMBAT, conserve_potions=True)
        base = Cycle5OnnxMacroPolicy(IT07_MACRO)
        forced = ForcePickMacro(Cycle5OnnxMacroPolicy(IT07_MACRO), {"DemonForm"})
        return [(play(s, cp, base), play(s, cp, forced)) for s in chunk]

    res = []
    with ThreadPoolExecutor(workers) as p:
        for o in p.map(w, [seeds[k::workers] for k in range(workers)]):
            res += o
    rows = []
    for b, f in res:
        rows.append({"seed": b["seed"], "taken_act": f["taken_act"],
                     "b_a2": float(b["act_index"] >= 2 or b["victory"]), "f_a2": float(f["act_index"] >= 2 or f["victory"]),
                     "b_v": float(b["victory"]), "f_v": float(f["victory"])})
    out = {"n": n, "groups": {}}
    groups = collections.defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups["taken" if r["taken_act"] is not None else "not_taken"].append(r)
        if r["taken_act"] is not None:
            groups[f"taken_in_act{r['taken_act'] + 1}"].append(r)
    for g, rs in sorted(groups.items()):
        da2 = _paired_ci(np.array([r["f_a2"] - r["b_a2"] for r in rs]))
        dv = _paired_ci(np.array([r["f_v"] - r["b_v"] for r in rs]))
        out["groups"][g] = {"n": len(rs), "base_a2": float(np.mean([r["b_a2"] for r in rs])),
                            "base_v": float(np.mean([r["b_v"] for r in rs])),
                            "d_a2": [da2["mean"], da2["ci95_low"], da2["ci95_high"]],
                            "d_v": [dv["mean"], dv["ci95_low"], dv["ci95_high"]]}
        print(g, json.dumps(out["groups"][g]))
    (ROOT / "experiments" / "it08_diag" / "force_demonform_subgroups.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
