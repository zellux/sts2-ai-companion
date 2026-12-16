"""Iteration 10: targeted pair interactions (card + relic, card + card, relic + relic) at the Act 3 Boss.

Random edits (`it10_combo_data`) almost never put a specific pair together (~13 times per pair), so they cannot
test named combinations. Here every real Act 3 Boss start is played with the same seeds under:
  base, +A for every single item, and +A+B for every candidate pair,
and the interaction of a pair is, per start (common random numbers across arms):
  I(A, B) = w(A+B) - w(A) - w(B) + w(base)
averaged over starts with a bootstrap CI. Starts that already own a relic of the pair are skipped for that
pair (the "add" would be a no-op); starts with 49+ cards are skipped (engine max 50).
Singles also cover every Act 3 Ancient option, so the Boss-value table for the Ancient pick is complete.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_combo_pairs --out experiments/it10_data/pairs_act3
  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_combo_pairs --out experiments/it10_data/pairs_act3 \
      --analyze experiments/it10_diag/combo_pairs_act3.json
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..protocol import ROOT
from .it10_combo_data import ACT3, COMBAT

GRID_CARDS = ["DemonForm", "CrimsonMantle", "Break", "Aggression", "Rupture", "TwinStrike", "SwordBoomerang",
              "Whirlwind", "Inflame", "Offering", "Bludgeon", "FeelNoPain"]
GRID_RELICS = ["Crossbow", "Sai", "MusicBox", "SneckoEye", "Fiddle", "Brimstone", "PaelsBlood", "Sozu", "Shuriken",
               "IronClub", "SpikedGauntlets", "TriBoomerang"]
CARD_PAIRS = [("DemonForm", "TwinStrike"), ("DemonForm", "SwordBoomerang"), ("DemonForm", "Whirlwind"),
              ("Inflame", "SwordBoomerang"), ("Inflame", "TwinStrike"), ("Inflame", "Whirlwind"),
              ("Rupture", "Offering"), ("Rupture", "Bloodletting"), ("Rupture", "Hemokinesis"),
              ("DarkEmbrace", "BurningPact"), ("DarkEmbrace", "FeelNoPain"), ("FeelNoPain", "TrueGrit"),
              ("FeelNoPain", "FiendFire"), ("Barricade", "BodySlam"), ("Juggernaut", "Impervious"),
              ("Barricade", "Impervious"), ("Rage", "Anger"), ("DemonForm", "Offering")]
RELIC_PAIRS = [("Shuriken", "Kunai"), ("Brimstone", "Shuriken"), ("Crossbow", "Sai"), ("Vajra", "Shuriken"),
               ("PenNib", "Nunchaku"), ("Akabeko", "Shuriken")]
EXTRA_CARD_RELIC: list[tuple[str, str]] = []  # all card x relic candidates are already in the grid
ACT3_ANCIENT = ["Astrolabe", "BeautifulBracelet", "BlackStar", "BlessedAntler", "BloodSoakedRose", "BrilliantScarf",
                "CallingBell", "ChoicesParadox", "Claws", "Crossbow", "DelicateFrond", "DiamondDiadem",
                "DistinguishedCape", "DustyTome", "EmptyCage", "Fiddle", "FurCoat", "Glitter", "IronClub",
                "JeweledMask", "JewelryBox", "LoomingFruit", "LordsParasol", "MeatCleaver", "MusicBox", "PandorasBox",
                "PhilosophersStone", "PreservedFog", "RunicPyramid", "Sai", "SereTalon", "SignetRing", "SneckoEye",
                "SpikedGauntlets", "TanxsWhistle", "ThrowingAxe", "TriBoomerang", "VelvetChoker", "WarHammer",
                "WhisperingEarring"]


def item(kind, name):
    return f"{kind}:{name}"


def arms():
    pairs = ([(item("card", c), item("relic", r)) for c in GRID_CARDS for r in GRID_RELICS]
             + [(item("card", a), item("card", b)) for a, b in CARD_PAIRS]
             + [(item("relic", a), item("relic", b)) for a, b in RELIC_PAIRS]
             + [(item("card", a), item("relic", b)) for a, b in EXTRA_CARD_RELIC])
    singles = sorted({x for p in pairs for x in p} | {item("relic", r) for r in ACT3_ANCIENT})
    return ["base"] + singles + ["+".join(p) for p in pairs], pairs


def _items(arm):
    return [] if arm == "base" else arm.split("+")


def _worker(args):
    path, chunk, arm_list, reps = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy

    out = []
    with Combat() as eng:
        pol = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
        for sid, c in chunk:
            rec = {"sid": sid, "w": {}}
            for arm in arm_list:
                deck, relics = list(c["deck"]), list(c["relics"])
                skip = False
                for it in _items(arm):
                    kind, name = it.split(":")
                    if kind == "card":
                        deck.append({"kind": name, "upgraded": 0})
                    elif name in relics:
                        skip = True
                    else:
                        relics.append(name)
                if skip:
                    continue
                ws = []
                for r in range(reps):
                    seed = zlib.crc32(f"{c['run_seed']}|{c['encounter']}|{sid}|pair|{r}".encode()) & 0x7FFFFFFF
                    try:
                        st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                                       max_energy=c.get("max_energy", 3), deck=deck, relics=relics, potions=c["potions"])
                        pol.reset_episode(seed)
                        for _ in range(800):
                            if st["status"] not in ("play", "decision") or not st.get("actions"):
                                break
                            st = eng.step(pol.act(st))
                        ws.append(int(st["status"] == "won"))
                    except Exception:
                        ws.append(-1)
                rec["w"][arm] = ws
            out.append(rec)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in out) + "\n")
    tmp.rename(path)
    return path.name


def _boot(d, rng, n=2000):
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def analyze(out_dir: Path, dest: Path):
    recs = [json.loads(l) for f in sorted(glob.glob(str(out_dir / "shard_*.jsonl"))) for l in open(f)]
    starts = json.loads((out_dir / "starts.json").read_text())
    _, pairs = arms()
    rng = np.random.default_rng(0)

    def wr(rec, arm):
        w = rec["w"].get(arm)
        if not w or min(w) < 0:
            return None
        return float(np.mean(w))

    rep = {"starts": len(recs), "base_win": float(np.mean([wr(r, "base") for r in recs if wr(r, "base") is not None])),
           "singles": {}, "pairs": []}
    single_arms = sorted({a for r in recs for a in r["w"] if a != "base" and "+" not in a})
    for a in single_arms:
        d = np.array([wr(r, a) - wr(r, "base") for r in recs if wr(r, a) is not None and wr(r, "base") is not None])
        lo, hi = _boot(d, rng)
        rep["singles"][a] = {"n": len(d), "delta": float(d.mean()), "lo": lo, "hi": hi}
    pv = []
    for a, b in dict.fromkeys(pairs):
        ab = f"{a}+{b}"
        rows = [(wr(r, ab), wr(r, a), wr(r, b), wr(r, "base")) for r in recs]
        rows = np.array([x for x in rows if None not in x])
        if len(rows) < 50:
            continue
        inter = rows[:, 0] - rows[:, 1] - rows[:, 2] + rows[:, 3]
        lo, hi = _boot(inter, rng)
        se = inter.std(ddof=1) / np.sqrt(len(inter))
        z = inter.mean() / max(se, 1e-9)
        from math import erf, sqrt
        p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        pv.append(p)
        # logit-scale interaction on pooled means: two items that each help multiply the odds, which already
        # looks super-additive in probability space at a 12% base; this is the part a logit-additive model misses
        lg = lambda q: np.log(np.clip(q, 1e-3, 1 - 1e-3) / (1 - np.clip(q, 1e-3, 1 - 1e-3)))  # noqa: E731
        fl = lambda mm: float(lg(mm[0]) - lg(mm[1]) - lg(mm[2]) + lg(mm[3]))  # noqa: E731
        bl = np.array([fl(rows[rng.integers(0, len(rows), len(rows))].mean(0)) for _ in range(1000)])
        mu = rows.mean(0)
        w_logit_add = float(1 / (1 + np.exp(-(lg(mu[1]) + lg(mu[2]) - lg(mu[3])))))
        rep["pairs"].append({"pair": ab, "n": len(rows), "interaction": float(inter.mean()), "lo": lo, "hi": hi, "p": p,
                             "logit_interaction": fl(mu), "logit_lo": float(np.quantile(bl, 0.025)),
                             "logit_hi": float(np.quantile(bl, 0.975)), "w_logit_additive": w_logit_add,
                             "w_base": float(rows[:, 3].mean()), "w_a": float(rows[:, 1].mean()),
                             "w_b": float(rows[:, 2].mean()), "w_ab": float(rows[:, 0].mean())})
    # Benjamini-Hochberg over all pairs
    order = np.argsort(pv)
    m = len(pv)
    q = np.empty(m)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, pv[i] * m / rank)
        q[i] = prev
    for i, row in enumerate(rep["pairs"]):
        row["q_bh"] = float(q[i])
    rep["pairs"].sort(key=lambda r: -r["interaction"])
    dest.write_text(json.dumps(rep, indent=1) + "\n")
    print("starts", rep["starts"], "base", round(rep["base_win"], 3))
    print("pairs with q<0.1:", [(r["pair"], round(100 * r["interaction"], 1), round(r["q_bh"], 3))
                                for r in rep["pairs"] if r["q_bh"] < 0.1])
    print("top 12:", [(r["pair"], round(100 * r["interaction"], 1), [round(100 * r["lo"], 1), round(100 * r["hi"], 1)])
                      for r in rep["pairs"][:12]])
    print("bottom 8:", [(r["pair"], round(100 * r["interaction"], 1)) for r in rep["pairs"][-8:]])
    lsig = sorted([r for r in rep["pairs"] if r["logit_lo"] > 0 or r["logit_hi"] < 0], key=lambda r: -r["logit_interaction"])
    print(f"logit-scale significant {len(lsig)}/{len(rep['pairs'])}:",
          [(r["pair"], round(r["logit_interaction"], 2), round(100 * r["w_ab"], 1), round(100 * r["w_logit_additive"], 1)) for r in lsig])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--starts-per-shard", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--analyze", type=Path, default=None)
    ap.add_argument("--max-starts", type=int, default=0)
    args = ap.parse_args()
    if args.analyze:
        analyze(args.out, args.analyze)
        return
    data = ROOT / "experiments" / "it09_data"
    starts = ([dict(c, split="train") for c in json.loads((data / "harvest_train.json").read_text()) if c["encounter"] in ACT3]
              + [dict(c, split="dev") for c in json.loads((data / "harvest_dev.json").read_text()) if c["encounter"] in ACT3])
    keep = [(i, c) for i, c in enumerate(starts) if len(c["deck"]) <= 48]
    if args.max_starts:
        keep = keep[: args.max_starts]
    arm_list, pairs = arms()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "starts.json").write_text(json.dumps(starts) + "\n")
    (args.out / "meta.json").write_text(json.dumps({"arms": arm_list, "reps": args.reps, "combat": str(COMBAT.relative_to(ROOT))}) + "\n")
    shards = [keep[i: i + args.starts_per_shard] for i in range(0, len(keep), args.starts_per_shard)]
    jobs = [(args.out / f"shard_{k:04d}.jsonl", sh, arm_list, args.reps) for k, sh in enumerate(shards)
            if not (args.out / f"shard_{k:04d}.jsonl").exists()]
    print(f"starts={len(keep)} arms={len(arm_list)} pairs={len(pairs)} fights~{len(keep) * len(arm_list) * args.reps} todo={len(jobs)}",
          flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(_worker, j) for j in jobs]), 1):
            el = time.time() - t0
            print(f"{f.result()} {n}/{len(jobs)} {el:.0f}s eta={el / n * (len(jobs) - n):.0f}s", flush=True)


if __name__ == "__main__":
    main()
