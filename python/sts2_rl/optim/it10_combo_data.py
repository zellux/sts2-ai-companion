"""Iteration 10: deck x relic combination data on real Boss starts (labels for a combination value model).

Single-card scans (It-08) found no card with a significant effect at the Act 3 Boss: one card is too small a
change, and an additive table cannot see combinations (card + card, card + relic). Here every real Boss start
gets `--variants` random combination edits, each played `--reps` times by the frozen pure It-09 combat policy:
  add_cards    - add 0-4 cards from the pool of cards seen in real decks (upgraded with p=0.4)
  remove_cards - remove 0-3 cards already in the deck (never below 8), so existing combos are also ablated
  smith        - upgrade 0-4 not-yet-upgraded cards
  add_relics   - add 0-3 relics from the pool of relics seen in real runs
  remove_relics- remove 0-2 relics the start already has (max_energy is the base 3 in every harvested start,
                 so relic energy comes from the relic itself; max-HP relics keep their pickup bonus)
HP, max HP, base energy and potions are kept. Variant 0 of each start is the unchanged base.
Only the edit is stored (indices into the base start), so rows stay small; shards are resumable.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_combo_data --out experiments/it10_data/combo_act3
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "it09_combat_package"
ACT3 = ("TEST_SUBJECT_BOSS", "QUEEN_BOSS", "AEONGLASS_BOSS")
ACT2 = ("KAISER_CRAB_BOSS", "THE_INSATIABLE_BOSS", "KNOWLEDGE_DEMON_BOSS")
BASIC = {"StrikeIronclad", "DefendIronclad"}
MAX_DECK = 50


def pools(cases):
    cards = collections.Counter(d["kind"] for c in cases for d in c["deck"])
    relics = collections.Counter(r for c in cases for r in c["relics"])
    return (sorted(k for k, n in cards.items() if n >= 5 and k not in BASIC),
            sorted(k for k, n in relics.items() if n >= 5))


def make_edit(c, rng, card_pool, relic_pool):
    n = len(c["deck"])
    k_rm = min(rng.randint(0, 3), max(0, n - 8))
    rm = sorted(rng.sample(range(n), k_rm))
    keep = [i for i in range(n) if i not in rm]
    cand = [i for i in keep if not c["deck"][i]["upgraded"]]
    smith = sorted(rng.sample(cand, min(len(cand), rng.randint(0, 4))))
    room = MAX_DECK - (n - k_rm)  # engine accepts at most 50 cards
    add = [[rng.choice(card_pool), int(rng.random() < 0.4)] for _ in range(min(room, rng.randint(0, 4)))]
    rrm = sorted(rng.sample(range(len(c["relics"])), min(len(c["relics"]), rng.randint(0, 2))))
    have = set(c["relics"])
    new = [r for r in relic_pool if r not in have]
    radd = rng.sample(new, min(len(new), rng.randint(0, 3)))
    return {"rm": rm, "smith": smith, "add": add, "rrm": rrm, "radd": radd}


def apply_edit(c, e):
    deck = [dict(d, upgraded=1) if i in e["smith"] else dict(d) for i, d in enumerate(c["deck"]) if i not in e["rm"]]
    deck += [{"kind": k, "upgraded": u} for k, u in e["add"]]
    relics = [r for i, r in enumerate(c["relics"]) if i not in e["rrm"]] + list(e["radd"])
    return deck, relics


def _worker(args):
    shard_path, items, reps = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy

    rows = []
    with Combat() as eng:
        pol = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
        for sid, vi, c, e in items:
            deck, relics = apply_edit(c, e)
            wins, hp_end, rounds, err = [], [], [], 0
            for r in range(reps):
                seed = zlib.crc32(f"{c['run_seed']}|{c['encounter']}|{sid}|{vi}|{r}".encode()) & 0x7FFFFFFF
                try:
                    st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                                   max_energy=c.get("max_energy", 3), deck=deck, relics=relics, potions=c["potions"])
                    pol.reset_episode(seed)
                    for _ in range(800):
                        if st["status"] not in ("play", "decision") or not st.get("actions"):
                            break
                        st = eng.step(pol.act(st))
                    wins.append(int(st["status"] == "won"))
                    hp_end.append(round(st.get("player", {}).get("hp", 0) / max(1, c["max_hp"]), 4) if st["status"] == "won" else 0.0)
                except Exception:  # engine rejected the variant (unsupported card/relic combination)
                    err += 1
            rows.append({"sid": sid, "v": vi, "e": e, "wins": wins, "hp_end": hp_end, "err": err})
    tmp = shard_path.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n")
    tmp.rename(shard_path)
    return shard_path.name, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bosses", default="act3", help="act3 | act2 | act23 | comma list of encounters")
    ap.add_argument("--variants", type=int, default=64)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-starts", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=400, help="variants per shard")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    bosses = {"act3": ACT3, "act2": ACT2, "act23": ACT2 + ACT3}.get(args.bosses, tuple(args.bosses.split(",")))
    data = ROOT / "experiments" / "it09_data"
    tr_all = json.loads((data / "harvest_train.json").read_text())
    dv_all = json.loads((data / "harvest_dev.json").read_text())
    card_pool, relic_pool = pools(tr_all)  # pools from train only
    starts = ([dict(c, split="train") for c in tr_all if c["encounter"] in bosses]
              + [dict(c, split="dev") for c in dv_all if c["encounter"] in bosses])
    if args.max_starts:
        random.Random(args.seed).shuffle(starts)
        starts = starts[: args.max_starts]

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"bosses": list(bosses), "variants": args.variants, "reps": args.reps, "seed": args.seed,
            "combat": str(COMBAT.relative_to(ROOT)), "card_pool": card_pool, "relic_pool": relic_pool}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (args.out / "starts.json").write_text(json.dumps(starts) + "\n")

    items = []
    for sid, c in enumerate(starts):
        rng = random.Random(zlib.crc32(f"{args.seed}|{sid}".encode()))
        items.append((sid, 0, c, {"rm": [], "smith": [], "add": [], "rrm": [], "radd": []}))
        for vi in range(1, args.variants):
            items.append((sid, vi, c, make_edit(c, rng, card_pool, relic_pool)))
    shards = [items[i: i + args.shard_size] for i in range(0, len(items), args.shard_size)]
    pad = len(str(len(shards)))
    jobs = []
    for k, sh in enumerate(shards):
        p = args.out / f"shard_{k:0{pad}d}.jsonl"
        if not p.exists():
            jobs.append((p, sh, args.reps))
    print(f"starts={len(starts)} variants={len(items)} fights={len(items) * args.reps} "
          f"shards={len(shards)} todo={len(jobs)} cards={len(card_pool)} relics={len(relic_pool)}", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(args.workers) as ex:
        for f in as_completed([ex.submit(_worker, j) for j in jobs]):
            name, n = f.result()
            done += 1
            el = time.time() - t0
            print(f"{name} rows={n} {done}/{len(jobs)} {el:.0f}s eta={el / done * (len(jobs) - done):.0f}s", flush=True)


if __name__ == "__main__":
    main()
