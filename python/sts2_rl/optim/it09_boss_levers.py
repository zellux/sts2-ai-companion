"""Iteration 9: which resource would turn Act 3 Boss losses into wins? (causal levers on real starts)

Each arm replays the same harvested Act 3 Boss start with the same seed and changes exactly one thing:
  base       - unchanged
  energy     - +1 max energy (damage *and* block throughput)
  hp_full    - start at full HP (survive longer at the same damage rate)
  hp_x15     - 1.5x max HP and current HP, capped at the engine's 200 (much longer survival)
  upgrade    - every card upgraded (deck quality)
  up3        - upgrade 3 more cards (non-basic first)   - roughly two extra Smiths
  up3_basic  - upgrade 3 more Strike/Defend only
  thin3      - remove 3 basic cards (Strikes first)    - roughly three extra card removals
  vajra      - add a Vajra relic (+1 Strength) when the deck does not already have one
Paired win-rate differences vs base per boss, with bootstrap CIs.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_boss_levers --out experiments/it09_diag/boss_levers_pure.json
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from .it09_act3_boss_trace import BOSSES, COMBAT
from .it09_search_targets import TEACHER, _case_seed

ARMS = ("base", "energy", "hp_full", "hp_x15", "upgrade", "vajra", "up3", "up3_basic", "thin3")
BASIC = {"StrikeIronclad", "DefendIronclad"}


def _apply(c, arm):
    c = copy.deepcopy(c)
    c.setdefault("max_energy", 3)
    if arm == "energy":
        c["max_energy"] += 1
    elif arm == "hp_full":
        c["hp"] = c["max_hp"]
    elif arm == "hp_x15":
        c["max_hp"] = min(200, int(c["max_hp"] * 1.5))  # engine caps max_hp at 200
        c["hp"] = min(c["max_hp"], int(c["hp"] * 1.5))
    elif arm == "upgrade":
        c["deck"] = [dict(d, upgraded=1) for d in c["deck"]]
    elif arm == "vajra":
        c["relics"] = list(c["relics"]) + ["Vajra"] if "Vajra" not in c["relics"] else list(c["relics"])
    elif arm in ("up3", "up3_basic"):
        # first 3 not-yet-upgraded cards (non-basic first for up3, basic only for up3_basic), deck order
        order = [i for i, d in enumerate(c["deck"]) if not d["upgraded"] and (d["kind"] in BASIC) == (arm == "up3_basic")]
        if arm == "up3":
            order += [i for i, d in enumerate(c["deck"]) if not d["upgraded"] and d["kind"] in BASIC]
        for i in order[:3]:
            c["deck"][i] = dict(c["deck"][i], upgraded=1)
    elif arm == "thin3":
        drop = ([i for i, d in enumerate(c["deck"]) if d["kind"] == "StrikeIronclad"]
                + [i for i, d in enumerate(c["deck"]) if d["kind"] == "DefendIronclad"])[:3]
        c["deck"] = [d for i, d in enumerate(c["deck"]) if i not in drop]
    return c


def _worker(args):
    chunk, arm, mode = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    out = []
    with Combat() as eng:
        pol = (InfosetSearchPolicy(eng, package_dir=COMBAT, config=TEACHER, conserve_potions=True) if mode == "search"
               else Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True))
        for ci, c0 in chunk:
            seed = _case_seed(c0, ci)
            c = _apply(c0, arm)
            if mode == "search":
                pol.reset_episode(seed)
                pol.set_act(2)
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"], max_energy=c["max_energy"],
                           deck=c["deck"], relics=c["relics"], potions=c["potions"])
            for _ in range(800):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                st = eng.step(pol.act(st))
            out.append((ci, st["status"] == "won"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pure", choices=["pure", "search"])
    ap.add_argument("--train-sample", type=int, default=100000)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = [c for c in json.loads((ROOT / "experiments/it09_data/harvest_dev.json").read_text()) if c["encounter"] in BOSSES]
    tr = [c for c in json.loads((ROOT / "experiments/it09_data/harvest_train.json").read_text()) if c["encounter"] in BOSSES]
    cases = dev + tr[: args.train_sample]
    idx = list(enumerate(cases))
    enc = np.array([c["encounter"] for c in cases])
    wins = {}
    for arm in args.arms.split(","):
        jobs = [(idx[w::args.workers], arm, args.mode) for w in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = sorted(r for part in ex.map(_worker, jobs) for r in part)
        wins[arm] = np.array([r[1] for r in rows], float)
        print(arm, {b: round(float(wins[arm][enc == b].mean()), 3) for b in BOSSES}, flush=True)
    rep = {"mode": args.mode, "n": len(cases), "per_boss": {}}
    for b in BOSSES:
        m = enc == b
        rep["per_boss"][b] = {"n": int(m.sum())}
        for arm, w in wins.items():
            row = {"win": float(w[m].mean())}
            if arm != "base":
                row["vs_base"] = _paired_ci(w[m] - wins["base"][m])
            rep["per_boss"][b][arm] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
