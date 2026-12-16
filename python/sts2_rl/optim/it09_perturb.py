"""Iteration 9: widen the combat training starts with perturbed copies of real Elite/Boss starts.

The combat policy only plays well on decks it has seen, and those decks come from one macro policy. A later
macro will build different decks (thinner, more upgrades, other relics), so every real start gets `--copies`
perturbed siblings. Each copy applies 1–3 of:
  add    - add 1–3 cards drawn from the pool of cards seen in real decks (upgraded with p=0.4)
  remove - remove 1–3 cards (never below 8)
  smith  - upgrade 2–6 not-yet-upgraded cards
  relic  - add 1–2 relics seen in real runs
  hp     - set HP to 35–100% of max
  potion - replace potions with 0–3 potions seen in real runs
Every copy is checked by resetting the engine once; invalid copies are dropped.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_perturb \
      --cases experiments/it09_data/harvest_train.json --out experiments/it09_data/harvest_train_aug.json
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import random
from pathlib import Path

OPS = ("add", "remove", "smith", "relic", "hp", "potion")


def pools(cases):
    cards = collections.Counter(d["kind"] for c in cases for d in c["deck"])
    relics = collections.Counter(r for c in cases for r in c["relics"])
    potions = collections.Counter(p for c in cases for p in c["potions"])
    # drop starter cards from the add pool; keep cards seen at least 5 times (real, engine-supported)
    cards = [k for k, n in cards.items() if n >= 5 and k not in ("StrikeIronclad", "DefendIronclad")]
    return cards, [k for k, n in relics.items() if n >= 5], [k for k, n in potions.items() if n >= 5]


def perturb(c, rng, card_pool, relic_pool, potion_pool):
    c = copy.deepcopy(c)
    ops = rng.sample(OPS, rng.randint(1, 3))
    for op in ops:
        if op == "add":
            for _ in range(rng.randint(1, 3)):
                c["deck"].append({"kind": rng.choice(card_pool), "upgraded": int(rng.random() < 0.4)})
        elif op == "remove":
            for _ in range(rng.randint(1, 3)):
                if len(c["deck"]) > 8:
                    c["deck"].pop(rng.randrange(len(c["deck"])))
        elif op == "smith":
            cand = [i for i, d in enumerate(c["deck"]) if not d["upgraded"]]
            for i in rng.sample(cand, min(len(cand), rng.randint(2, 6))):
                c["deck"][i] = dict(c["deck"][i], upgraded=1)
        elif op == "relic":
            new = [r for r in relic_pool if r not in c["relics"]]
            c["relics"] = list(c["relics"]) + rng.sample(new, min(len(new), rng.randint(1, 2)))
        elif op == "hp":
            c["hp"] = max(1, int(c["max_hp"] * rng.uniform(0.35, 1.0)))
        elif op == "potion":
            c["potions"] = [rng.choice(potion_pool) for _ in range(rng.randint(0, 3))]
    c["perturb"] = sorted(ops)
    return c


def _valid(c, eng):
    try:
        st = eng.reset(seed=1, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"], max_energy=c.get("max_energy", 3),
                       deck=c["deck"], relics=c["relics"], potions=c["potions"])
        return st["status"] in ("play", "decision")
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from combat import Combat

    cases = json.loads(args.cases.read_text())
    card_pool, relic_pool, potion_pool = pools(cases)
    rng = random.Random(args.seed)
    out, bad, ops = [], 0, collections.Counter()
    with Combat() as eng:
        for c in cases:
            out.append(dict(c, perturb=[]))
            for k in range(args.copies):
                p = perturb(c, rng, card_pool, relic_pool, potion_pool)
                p["run_seed"] = f"{c['run_seed']}~p{k}"  # distinct combat seed for the copy
                if _valid(p, eng):
                    out.append(p)
                    ops.update(p["perturb"])
                else:
                    bad += 1
    args.out.write_text(json.dumps(out) + "\n")
    print(json.dumps({"real": len(cases), "perturbed": len(out) - len(cases), "invalid": bad, "ops": dict(ops),
                      "pools": [len(card_pool), len(relic_pool), len(potion_pool)]}))


if __name__ == "__main__":
    main()
