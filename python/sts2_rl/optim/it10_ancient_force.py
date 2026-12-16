"""Iteration 10: does picking the Act 3 Ancient relic by Boss value win more runs? (whole-run intervention)

The combo data (`it10_combo_effects`) gives each relic's value when added to a real Act 3 Boss start. On the
Ancient screen at the start of Act 3 the It-07 macro's pick was 5.8% Act 3 Boss win rate below the best option
by that table - but that table only sees the Boss fight (no hallway effects, no pickup bonuses, no Sozu /
Ectoplasm downsides). This test plays it out: It-09 combat + It-08 macro, pure, deterministic. For each seed
that reaches the Act 3 Ancient, every option is forced in turn (the model's own option reuses the base run) and
the run is played to the end. All options of a screen share the same prefix, so differences are paired.

Reports victory rate of (a) the model's pick, (b) the Boss-table pick (table fitted on independent combo data,
so no cross-fitting is needed), (c) the per-screen best (oracle, upper bound), plus per-relic advantage.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_ancient_force --n 4000
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "it09_combat_package"
MACRO = ROOT / "experiments" / "it08_macro_package"
ACT3_INDEX = 2


def _play(eng, cp, mp, seed: str, force_j: int | None):
    st = eng.run_reset(seed)
    mp.reset_episode()
    screen = None
    a3_boss = None  # None = never reached, else won?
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
        opts = [j for j, a in enumerate(acts) if a.get("type") == "ancient_option"]
        if opts and int(st["act_index"]) == ACT3_INDEX and screen is None:
            screen = {"options": [acts[j].get("relic_kind") for j in opts],
                      "model": opts.index(i) if i in opts else None, "floor": st.get("total_floor"),
                      "hp": st.get("hp"), "max_hp": st.get("max_hp")}
            if force_j is not None and force_j < len(opts):
                i = opts[force_j]
        st = eng.run_step(i)
    won = st.get("phase") == "victory"
    return won, int(st.get("act_index", 0)), st.get("total_floor"), screen


def _work(seeds):
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    out = []
    with Combat() as eng:
        for s in seeds:
            won, act, floor, sc = _play(eng, cp, mp, s, None)
            rec = {"seed": s, "won": won, "act": act, "floor": floor, "screen": sc}
            if sc is not None and sc["model"] is not None:
                res = []
                for j in range(len(sc["options"])):
                    if j == sc["model"]:
                        res.append([won, floor])
                    else:
                        w, _, f, _ = _play(eng, cp, mp, s, j)
                        res.append([w, f])
                rec["outcomes"] = res
            out.append(rec)
    return out


def analyze(runs, table):
    rows = [r for r in runs if r.get("outcomes")]
    model, tab, best = [], [], []
    adv = collections.defaultdict(list)
    regret_tab = []
    for r in rows:
        sc, o = r["screen"], np.array([float(x[0]) for x in r["outcomes"]])
        names = sc["options"]
        model.append(o[sc["model"]])
        j = int(np.argmax([table.get(n, 0.0) for n in names]))
        tab.append(o[j])
        best.append(o.max())
        regret_tab.append(max(table.get(n, 0.0) for n in names) - table.get(names[sc["model"]], 0.0))
        for n, v in zip(names, o):
            adv[n].append(v - o.mean())
    model, tab, best = map(np.array, (model, tab, best))
    rel = {}
    for n, d in adv.items():
        ci = _paired_ci(np.array(d)) if len(d) >= 5 else {"mean": float(np.mean(d))}
        rel[n] = {"n": len(d), "boss_value": table.get(n), **ci}
    return {"screens": len(rows), "runs": len(runs),
            "victory_model": float(model.mean()), "victory_table": float(tab.mean()), "victory_oracle": float(best.mean()),
            "table_minus_model": _paired_ci(tab - model), "oracle_minus_model": _paired_ci(best - model),
            "table_agrees_with_model": float(np.mean(np.array(regret_tab) == 0)),
            "table_regret_of_model": float(np.mean(regret_tab)), "relic_adv": rel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--prefix", default="S10ANC")
    ap.add_argument("--effects", type=Path, default=ROOT / "experiments/it10_diag/combo_item_effects.json")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/it10_diag/ancient_force_act3.json")
    args = ap.parse_args()
    eff = json.loads(args.effects.read_text())["act3"]["effects"]
    table = {n[len("+relic:"):]: b for n, b, _, _ in eff if n.startswith("+relic:")}
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    chunks = [seeds[k::args.workers * 4] for k in range(args.workers * 4)]
    with ProcessPoolExecutor(args.workers) as ex:
        runs = [r for part in ex.map(_work, chunks) for r in part]
    rep = analyze(runs, table)
    args.out.write_text(json.dumps({**rep, "n": args.n}, indent=1) + "\n")
    args.out.with_name(args.out.stem + "_runs.json").write_text(json.dumps(runs) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "relic_adv"}, indent=1))
    ranked = sorted(rep["relic_adv"].items(), key=lambda kv: -kv[1]["mean"])
    print("top:", [(k, v["n"], round(v["mean"], 3), v["boss_value"] and round(v["boss_value"], 3)) for k, v in ranked[:15]])
    print("bottom:", [(k, v["n"], round(v["mean"], 3), v["boss_value"] and round(v["boss_value"], 3)) for k, v in ranked[-10:]])


if __name__ == "__main__":
    main()
