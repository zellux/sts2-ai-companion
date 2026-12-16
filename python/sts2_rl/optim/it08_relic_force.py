"""Iteration 8: causal value of Ancient relic choices (forced counterfactuals over whole runs).

Every Ancient screen offers exactly 3 relics and no skip. For each run seed and each Ancient screen k
(Neow + start of Acts 2/3), replay the run with the It-07 policies (greedy, deterministic) but force option
j (j = 0..2) at screen k, then play to the end. All three outcomes of a screen share the same prefix, so
differences between options are paired.

Outcome = acts cleared (0..3, a victory counts 3). Reports
  * per relic: mean(outcome | forced r) - mean over the screen's 3 options, with a bootstrap CI;
  * the It-07 macro's regret: outcome of the best option by a value table fitted on the other half of
    the seeds (cross-fitted, so no self-selection) minus the outcome of the model's own pick.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_relic_force --n 600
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


def _play(eng, cp, mp, seed: str, force_k: int | None, force_j: int | None):
    st = eng.run_reset(seed)
    mp.reset_episode()
    k = -1
    screens = []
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
        if opts:
            k += 1
            names = [acts[j].get("relic_kind") for j in opts]
            screens.append({"act": int(st["act_index"]), "options": names,
                            "model": opts.index(i) if i in opts else None})
            if force_k == k and force_j is not None and force_j < len(opts):
                i = opts[force_j]
        st = eng.run_step(i)
    won = st.get("phase") == "victory"
    return (3 if won else min(int(st.get("act_index", 0)), 2)), won, screens


def _work(seeds):
    from combat import Combat

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    out = []
    with Combat() as eng:
        for s in seeds:
            base_score, base_won, screens = _play(eng, cp, mp, s, None, None)
            rec = {"seed": s, "base": base_score, "base_won": base_won, "screens": []}
            for k, sc in enumerate(screens):
                res = []
                for j in range(len(sc["options"])):
                    if j == sc["model"]:
                        res.append([base_score, base_won])
                    else:
                        sco, w, _ = _play(eng, cp, mp, s, k, j)
                        res.append([sco, w])
                rec["screens"].append({**sc, "k": k, "outcomes": res})
            out.append(rec)
    return out


def analyze(runs):
    # per-relic advantage vs the screen mean
    adv = collections.defaultdict(list)
    for r in runs:
        for sc in r["screens"]:
            o = np.array([x[0] for x in sc["outcomes"]], dtype=float)
            for name, v in zip(sc["options"], o):
                adv[name].append(v - o.mean())
    table = {}
    for name, d in adv.items():
        ci = _paired_ci(np.array(d)) if len(d) >= 5 else {"mean": float(np.mean(d)), "ci95_low": float("nan"), "ci95_high": float("nan")}
        table[name] = {"n": len(d), "adv": ci["mean"], "lo": ci["ci95_low"], "hi": ci["ci95_high"]}
    # cross-fitted regret of the model's choice
    seeds = sorted({r["seed"] for r in runs})
    half = {s: i % 2 for i, s in enumerate(seeds)}
    diffs = []
    for h in (0, 1):
        fit = collections.defaultdict(list)
        for r in runs:
            if half[r["seed"]] == h:
                continue
            for sc in r["screens"]:
                o = np.array([x[0] for x in sc["outcomes"]], dtype=float)
                for name, v in zip(sc["options"], o):
                    fit[name].append(v - o.mean())
        val = {k: (np.mean(v) * len(v) / (len(v) + 10.0)) for k, v in fit.items()}  # shrink small n
        for r in runs:
            if half[r["seed"]] != h:
                continue
            for sc in r["screens"]:
                if sc["model"] is None:
                    continue
                o = [x[0] for x in sc["outcomes"]]
                best = int(np.argmax([val.get(n, 0.0) for n in sc["options"]]))
                diffs.append(o[best] - o[sc["model"]])
    regret = _paired_ci(np.array(diffs, dtype=float))
    agree = None
    return table, regret, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--prefix", default="S8RELF")
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    with ThreadPoolExecutor(args.workers) as ex:
        runs = [r for part in ex.map(_work, [seeds[k::args.workers] for k in range(args.workers)]) for r in part]
    table, regret, _ = analyze(runs)
    out = ROOT / "experiments" / "it08_diag" / f"relic_force_ancient_{args.n}.json"
    out.write_text(json.dumps({"n": args.n, "runs": runs, "relic_adv": table, "model_regret": regret}))
    ranked = sorted(table.items(), key=lambda kv: -kv[1]["adv"])
    print("model regret (cross-fitted best - model pick, acts cleared per screen):",
          {k: round(v, 4) for k, v in regret.items()})
    print("top:", [(k, v["n"], round(v["adv"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in ranked[:20]])
    print("bottom:", [(k, v["n"], round(v["adv"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in ranked[-15:]])
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
