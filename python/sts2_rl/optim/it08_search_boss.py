"""Iteration 8 (direction A): how much does lookahead search help on real Boss starts?

The resource-value test showed Act 3 Bosses are a combat-skill wall (base 7.4%, every resource
adds at most +8%). Before training, measure whether search closes part of that gap.

Search here is reproducible: no wall-clock budget (budget_ms = inf), so a decision depends only
on the state, the config and the episode seed. HP penalty in leaf values is 0 for Boss fights
(HP after a Boss is worthless at A0).

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_search_boss \
        --cases experiments/it08_combat/harvest_dev.json --act GLORY \
        --out experiments/it08_diag/search_boss_glory.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from combat import Combat
from ..eval import _paired_ci, save_json
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.infoset_search import InfosetSearchPolicy, SearchConfig
from .it08_crab import IT07_COMBAT

ARMS = {
    "pure": None,
    "search_b3k6d18": SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=math.inf,
                                   conf_thresh=0.90, hp_penalty_coef=0.0),
    "search_b4k8d40": SearchConfig(top_b=4, worlds=8, rollout_depth=40, budget_ms=math.inf,
                                   conf_thresh=0.95, hp_penalty_coef=0.0),
}


def run(cases, arms, reps, workers, combat_pkg):
    jobs = [(i, a, r) for i in range(len(cases)) for a in arms for r in range(reps)]
    buckets = [jobs[k::workers] for k in range(workers)]

    def worker(chunk):
        out = []
        with Combat() as eng:
            pure = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
            srch = {a: InfosetSearchPolicy(eng, package_dir=combat_pkg, config=cfg, conserve_potions=True)
                    for a, cfg in ARMS.items() if cfg is not None and a in arms}
            for i, a, r in chunk:
                c = cases[i]
                seed = 500009 + 7919 * i + r
                pol = pure if a == "pure" else srch[a]
                if a != "pure":
                    pol.reset_episode(seed)
                    pol.set_act(2 if c["act"] == "GLORY" else 1)
                st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                               max_energy=c.get("max_energy", 3), deck=c["deck"], relics=c["relics"],
                               potions=c["potions"])
                t0, n_dec = time.perf_counter(), 0
                for _ in range(400):
                    if st["status"] not in ("play", "decision") or not st.get("actions"):
                        break
                    st = eng.step(pol.act(st))
                    n_dec += 1
                ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_dec)
                out.append((i, a, r, st["status"] == "won", ms))
        return out

    res = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for o in pool.map(worker, buckets):
            res.extend(o)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--act", choices=["HIVE", "GLORY"], default="GLORY")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--combat-pkg", type=Path, default=IT07_COMBAT)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cases = [x for x in json.loads(a.cases.read_text())["hard"] if x["room"] == "Boss" and x["act"] == a.act]
    if a.limit:
        cases = cases[: a.limit]
    res = run(cases, a.arms, a.reps, a.workers, a.combat_pkg)
    n = len(cases)
    win = {arm: np.zeros(n) for arm in a.arms}
    ms = {arm: [] for arm in a.arms}
    for i, arm, r, won, t in res:
        win[arm][i] += won / a.reps
        ms[arm].append(t)
    encs = sorted({c["encounter"] for c in cases})
    summ = {"n_cases": n, "reps": a.reps, "arms": {}}
    for arm in a.arms:
        row = {"win": float(win[arm].mean()), "ms_per_decision_mean": float(np.mean(ms[arm])),
               "by_encounter": {e: float(np.mean([win[arm][i] for i, c in enumerate(cases) if c["encounter"] == e]))
                                for e in encs}}
        if arm != "pure" and "pure" in win:
            ci = _paired_ci(win[arm] - win["pure"])
            row["delta_vs_pure"] = [ci["mean"], ci["ci95_low"], ci["ci95_high"]]
        summ["arms"][arm] = row
        print(arm, json.dumps(row))
    save_json(summ, a.out)


if __name__ == "__main__":
    main()
