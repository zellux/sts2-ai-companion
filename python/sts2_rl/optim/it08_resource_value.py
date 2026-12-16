"""Iteration 8: causal value of resources entering a Boss fight.

Observational splits ("winners entered with more HP") are confounded by deck strength and can
leak the outcome. Here every arm replays the same real Boss starts (harvested from It-07 runs on
S8DEV seeds) with the same combat policy and engine seeds; exactly one resource is changed per arm.
The paired win-rate delta vs `base` is what that resource is worth to this combat model, which
tells the macro policy what to save up before a Boss.

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_resource_value \
        --cases experiments/it08_combat/harvest_dev.json --out experiments/it08_diag/resource_value_v5.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from combat import Combat
from ..eval import _paired_ci, save_json
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from .it08_crab import IT07_COMBAT

POTION_POOL = ["PowerPotion", "SkillPotion", "FirePotion", "StrengthPotion", "AttackPotion", "DexterityPotion"]
BASIC = {"StrikeIronclad", "DefendIronclad"}


def _upgrade(deck, n, rng, pool_filter):
    deck = [dict(c) for c in deck]
    idx = [i for i, c in enumerate(deck) if not c["upgraded"] and pool_filter(c)]
    for i in rng.sample(idx, min(n, len(idx))):
        deck[i]["upgraded"] = 1
    return deck


def intervene(case: dict[str, Any], arm: str, rng: random.Random) -> dict[str, Any] | None:
    c = dict(case)
    mh = c["max_hp"]
    if arm == "base":
        return c
    if arm == "hp_full":
        c["hp"] = mh
    elif arm == "hp_minus20":
        c["hp"] = max(1, c["hp"] - int(round(0.20 * mh)))
    elif arm == "hp_plus20":
        c["hp"] = min(mh, c["hp"] + int(round(0.20 * mh)))
    elif arm == "potion_plus1":
        c["potions"] = list(c["potions"]) + [rng.choice(POTION_POOL)]
    elif arm == "potions_none":
        c["potions"] = []
    elif arm == "upgrade_2":
        c["deck"] = _upgrade(c["deck"], 2, rng, lambda k: k["kind"] not in BASIC)
    elif arm == "remove_2_strikes":
        deck, removed = [], 0
        for k in c["deck"]:
            if k["kind"] == "StrikeIronclad" and removed < 2:
                removed += 1
                continue
            deck.append(k)
        c["deck"] = deck
    elif arm == "energy_plus1":
        c["max_energy"] = int(c.get("max_energy", 3)) + 1
    elif arm.startswith("add_"):
        name = arm[4:]
        pool = CATEGORY_POOLS.get(name)
        kind = rng.choice(pool) if pool else name
        deck = list(c["deck"])
        if len(deck) >= 50:  # engine limit: swap out one basic card instead of growing past 50
            j = next((i for i, k in enumerate(deck) if k["kind"] in BASIC), 0)
            deck.pop(j)
        c["deck"] = deck + [{"kind": kind, "upgraded": 0}]
    elif arm.startswith("remove_all_"):
        kind = arm[len("remove_all_"):]
        c["deck"] = [k for k in c["deck"] if k["kind"] != kind]
    else:
        raise ValueError(arm)
    return c


# Ironclad card pools by type (engine CardType), for "add one random card of this type" arms.
CATEGORY_POOLS = {
    "random_power": ["Aggression", "Barricade", "Corruption", "CrimsonMantle", "Cruelty", "DarkEmbrace",
                     "DemonForm", "FeelNoPain", "Hellraiser", "Inferno", "Inflame", "Juggernaut", "Rupture",
                     "Stampede", "StoneArmor", "Unmovable", "Vicious"],
    "random_attack": ["Bludgeon", "Breakthrough", "Bully", "Cinder", "Conflagration", "Dismantle", "FiendFire",
                      "Headbutt", "Hemokinesis", "IronWave", "Mangle", "MoltenFist", "PommelStrike", "Rampage",
                      "SetupStrike", "Spite", "Stomp", "SwordBoomerang", "TearAsunder", "Thrash", "Thunderclap",
                      "TwinStrike", "Unrelenting", "Uppercut", "Whirlwind", "PerfectedStrike"],
    "random_skill": ["Armaments", "BattleTrance", "BloodWall", "Bloodletting", "BurningPact", "Colossus",
                     "DarkShackles", "FlameBarrier", "Impervious", "Offering", "SecondWind", "ShrugItOff",
                     "Taunt", "TrueGrit", "Rage", "Stoke"],
}

def all_card_arms() -> list[str]:
    """add_<card> for every Attack/Skill/Power in the combat vocab (no basics, curses, statuses)."""
    import os
    import re
    from ..protocol import ROOT as _ROOT
    from ..stage4.combat_policies import Stage2OnnxCombatPolicy as _P
    d = _ROOT / "third_party" / "spireborn" / "crates" / "sts2-core" / "src" / "content" / "cards"
    vocab = _P(package_dir=IT07_COMBAT).protocol.card_to_idx
    arms = []
    for k in sorted(vocab):
        if k.startswith("__") or k in BASIC or k == "MadScience":
            continue
        f = d / (re.sub(r"(?<!^)(?=[A-Z])", "_", k).lower() + ".rs")
        if not os.path.exists(f):
            continue
        m = re.search(r"CardType::(\w+)", f.read_text())
        if m and m.group(1) in ("Attack", "Skill", "Power"):
            arms.append(f"add_{k}")
    return arms


DECK_ARMS = ["base", "add_random_power", "add_random_attack", "add_random_skill",
             "add_Inflame", "add_DemonForm", "add_FeelNoPain", "add_Barricade", "add_Impervious",
             "add_FlameBarrier", "add_ShrugItOff", "add_BattleTrance", "add_Offering", "add_Bludgeon",
             "add_Whirlwind", "add_Anger", "remove_all_Anger"]

ARMS = ["base", "hp_full", "hp_plus20", "hp_minus20", "potion_plus1", "potions_none", "upgrade_2",
        "remove_2_strikes", "energy_plus1"]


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


def run(cases, arms, reps, workers, combat_pkg):
    jobs = [(i, a, r) for i in range(len(cases)) for a in arms for r in range(reps)]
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


def summarize(cases, res, arms, reps):
    win = defaultdict(lambda: np.zeros(len(cases)))
    bad = defaultdict(lambda: np.zeros(len(cases), dtype=bool))
    for i, a, r, won, _ in res:
        if won is None:
            bad[a][i] = True
        else:
            win[a][i] += won / reps
    groups = {"ALL": list(range(len(cases)))}
    for i, c in enumerate(cases):
        groups.setdefault(c["act"], []).append(i)
        groups.setdefault(c["encounter"], []).append(i)
    out = {}
    for g, idx in groups.items():
        idx = np.array(idx)
        row = {"n": int(len(idx)), "base": float(win["base"][idx].mean())}
        for a in arms:
            if a == "base":
                continue
            ok = idx[~bad[a][idx] & ~bad["base"][idx]]
            if len(ok) == 0:
                row[a] = {"win": None, "delta": float("nan"), "ci": [float("nan"), float("nan")], "errors": int(len(idx))}
                continue
            ci = _paired_ci(win[a][ok] - win["base"][ok])
            row[a] = {"win": float(win[a][ok].mean()), "delta": ci["mean"], "ci": [ci["ci95_low"], ci["ci95_high"]],
                      "errors": int(len(idx) - len(ok))}
        out[g] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--combat-pkg", type=Path, default=IT07_COMBAT)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=["resource", "deck", "allcards"], default="resource")
    ap.add_argument("--max-per-act", type=int, default=0, help="cap Boss starts per act (first N)")
    ap.add_argument("--act", choices=["HIVE", "GLORY"], default=None)
    ap.add_argument("--arms", nargs="+", default=None, help="subset of arms (base is always included)")
    a = ap.parse_args()
    arms = {"resource": ARMS, "deck": DECK_ARMS}.get(a.set) or ["base"] + all_card_arms()
    if a.arms:
        arms = ["base"] + [x for x in a.arms if x != "base"]
    cases = [x for x in json.loads(a.cases.read_text())["hard"]
             if x["room"] == "Boss" and (a.act is None or x["act"] == a.act)]
    if a.max_per_act:
        per: dict[str, int] = defaultdict(int)
        kept = []
        for x in cases:
            if per[x["act"]] < a.max_per_act:
                per[x["act"]] += 1
                kept.append(x)
        cases = kept
    res = run(cases, arms, a.reps, a.workers, a.combat_pkg)
    summ = summarize(cases, res, arms, a.reps)
    for g, row in summ.items():
        print(f"{g:22s} n={row['n']:4d} base={row['base']:.3f}")
        for arm in arms[1:]:
            r = row[arm]
            print(f"    {arm:20s} {r['delta']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_json({"arms": arms, "reps": a.reps, "act": a.act, "summary": summ}, a.out)


if __name__ == "__main__":
    main()
