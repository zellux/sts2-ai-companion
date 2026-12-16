"""Iteration 8: card value by act x room type (Monster / Elite / Boss) for Combat v5.

For each of the 137 Ironclad cards, add one copy to real combat starts (harvested from It-07 runs on
S8DEV seeds, all three acts) and replay with the same engine seed. Per (act, room) group we report:
  * win: paired win-rate delta vs base (what matters for Bosses);
  * hp_end: paired delta in HP left after the fight as a share of max HP, 0 if lost
    (what matters for Monster / Elite fights, where nearly every fight is won).
The base arm is replayed `base_reps` times and averaged, so the shared baseline is less noisy than in
the first Boss-only scan (whose Act 2 deltas carried a common offset).

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_card_value_rooms \
        --cases experiments/it08_combat/harvest_dev_all.json --per-group 200 \
        --out experiments/it08_diag/card_value_rooms_v5.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from combat import Combat
from ..eval import _paired_ci, save_json
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from .it08_crab import IT07_COMBAT
from .it08_resource_value import all_card_arms, intervene


def play(policy, case, seed, eng) -> tuple[bool, float]:
    st = eng.reset(seed=seed, encounter=case["encounter"], hp=case["hp"], max_hp=case["max_hp"],
                   max_energy=case.get("max_energy", 3), deck=case["deck"], relics=case["relics"],
                   potions=case["potions"])
    for _ in range(400):
        if st["status"] not in ("play", "decision") or not st.get("actions"):
            break
        st = eng.step(policy.act(st))
    won = st["status"] == "won"
    return won, (int(st["player"]["hp"]) / case["max_hp"]) if won else 0.0


def run(cases, arms, base_reps, workers, combat_pkg):
    jobs = [(i, a, r) for i in range(len(cases)) for a in arms for r in range(base_reps if a == "base" else 1)]
    random.Random(0).shuffle(jobs)  # balance slow Boss fights across workers
    buckets = [jobs[k::workers] for k in range(workers)]

    def worker(chunk):
        pol = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
        out = []
        eng = Combat()
        for i, a, r in chunk:
            c = intervene(cases[i], a, random.Random(31337 * i + 7))
            try:
                won, hp = play(pol, c, seed=500009 + 7919 * i + r, eng=eng)
            except Exception as exc:  # engine rejects a card/state: drop this (case, arm) pair
                out.append((i, a, r, None, repr(exc)[:200]))
                eng.__exit__(None, None, None)
                eng = Combat()
                continue
            out.append((i, a, r, won, hp))
        eng.__exit__(None, None, None)
        return out

    res = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for o in pool.map(worker, buckets):
            res.extend(o)
    return res


def summarize(cases, res, arms):
    n = len(cases)
    win = defaultdict(lambda: np.zeros(n))
    hp = defaultdict(lambda: np.zeros(n))
    cnt = defaultdict(lambda: np.zeros(n))
    for i, a, r, won, h in res:
        if won is None:
            continue
        win[a][i] += won
        hp[a][i] += h
        cnt[a][i] += 1
    groups: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cases):
        groups[f"{c['act']}/{c['room']}"].append(i)
    out = {}
    for g, idx in sorted(groups.items()):
        idx = np.array(idx)
        ok_b = cnt["base"][idx] > 0
        bw = win["base"][idx][ok_b] / cnt["base"][idx][ok_b]
        bh = hp["base"][idx][ok_b] / cnt["base"][idx][ok_b]
        row = {"n": int(len(idx)), "base_win": float(bw.mean()), "base_hp_end": float(bh.mean()), "cards": {}}
        for a in arms:
            if a == "base":
                continue
            ok = idx[(cnt[a][idx] > 0) & (cnt["base"][idx] > 0)]
            if len(ok) == 0:
                continue
            aw, ah = win[a][ok] / cnt[a][ok], hp[a][ok] / cnt[a][ok]
            bw2, bh2 = win["base"][ok] / cnt["base"][ok], hp["base"][ok] / cnt["base"][ok]
            cw, ch = _paired_ci(aw - bw2), _paired_ci(ah - bh2)
            row["cards"][a[4:]] = {"win": [cw["mean"], cw["ci95_low"], cw["ci95_high"]],
                                   "hp_end": [ch["mean"], ch["ci95_low"], ch["ci95_high"]],
                                   "errors": int(len(idx) - len(ok))}
        out[g] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=200)
    ap.add_argument("--base-reps", type=int, default=4)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--combat-pkg", type=Path, default=IT07_COMBAT)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.cases.read_text())
    pool = d.get("act1", []) + d["normal"] + d["hard"]
    rng = random.Random(8)
    by: dict[tuple[str, str], list] = defaultdict(list)
    for x in pool:
        by[(x["act"], x["room"])].append(x)
    cases = []
    for k in sorted(by):
        xs = by[k][:]
        rng.shuffle(xs)
        cases += xs[: a.per_group]
    arms = ["base"] + all_card_arms()
    res = run(cases, arms, a.base_reps, a.workers, a.combat_pkg)
    summ = summarize(cases, res, arms)
    for g, row in summ.items():
        print(f"{g:18s} n={row['n']} base win={row['base_win']:.3f} hp_end={row['base_hp_end']:.3f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_json({"per_group": a.per_group, "base_reps": a.base_reps, "groups": summ}, a.out)


if __name__ == "__main__":
    main()
