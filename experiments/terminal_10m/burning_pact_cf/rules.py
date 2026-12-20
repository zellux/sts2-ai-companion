"""Fixed-rule estimates from screening worlds (no selection involved, so unbiased per rule).

Rules at the first window: play Burning Pact now and exhaust
  f8top   the target F8 itself prefers at the exhaust prompt
  junk    a curse or status if present, else F8's preferred target
  defend  an unupgraded Defend if present, else F8's preferred target
compared with orig (F8's own action) on the same four paired worlds.
"""
from collections import defaultdict
import gzip, json, os, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("BPCF_OUT", ROOT / "target/burning_pact_cf"))
JUNK = {"Clumsy", "Burn", "Wound", "Dazed", "Slimed", "Injury", "Decay", "Doubt", "Regret", "Shame", "Writhe",
        "Parasite", "Normality", "Pain", "Guilty", "Debt", "Infection", "Greed", "SpoilsMap", "Wither", "Void",
        "Beckon", "Folly", "AscendersBane", "BadLuck", "Toxic", "Disintegration", "Frantic", "Soot", "MindRot",
        "Sloth", "WasteAway", "Poor", "Spore", "Lantern", "Bound", "Clumsiness"}
rows = defaultdict(lambda: defaultdict(list))
for f in sorted((OUT / "windows").glob("*.json.gz")):
    r = json.load(gzip.open(f, "rt"))
    for e in r["entries"]:
        w = e.get("window")
        if not w or not w.get("restored"):
            continue
        sr = w["screen_raw"]; pp = w.get("pick_probs") or {}
        top = max(pp, key=pp.get) if pp else None
        junk = [t for t in pp if t.split("+")[0] in JUNK]
        rule = dict(f8top=top, junk=(junk[0] if junk else top),
                    defend=("DefendIronclad+0" if "DefendIronclad+0" in pp else top))
        for name, t in rule.items():
            cand = sr.get(f"bp:{t}")
            if cand is None:
                continue
            for (bw, bh, bp), (cw, ch, cp) in zip(sr["orig"], cand):
                if bw is None or cw is None:
                    continue
                for grp in ("all", w["room"]):
                    rows[name][grp].append((r["seed"], int(cw) - int(bw), (ch - bh) if (bw and cw) else None, cp - bp))
def ci(items, idx, n=3000):
    by = defaultdict(list)
    for it in items:
        if it[idx] is not None: by[it[0]].append(it[idx])
    keys = sorted(by); rng = random.Random(0); vals = []
    for _ in range(n):
        s = c = 0
        for _ in keys:
            v = by[rng.choice(keys)]; s += sum(v); c += len(v)
        vals.append(s / max(1, c))
    vals.sort(); tot = [x for k in keys for x in by[k]]
    return sum(tot) / max(1, len(tot)), vals[int(.025 * n)], vals[int(.975 * n)]
res = {}
for name, g in rows.items():
    for grp, items in sorted(g.items()):
        w = ci(items, 1); h = ci(items, 2); p = ci(items, 3)
        res[f"{name}/{grp}"] = dict(pairs=len(items), win_pp=[round(100 * x, 2) for x in w], hp=[round(x, 2) for x in h],
                                    potions=[round(x, 3) for x in p],
                                    gained=sum(i[1] > 0 for i in items), lost=sum(i[1] < 0 for i in items))
        print(f"{name:7s} {grp:8s} pairs {len(items):5d} win {100*w[0]:+.2f}pp [{100*w[1]:+.2f},{100*w[2]:+.2f}] "
              f"gained {res[f'{name}/{grp}']['gained']} lost {res[f'{name}/{grp}']['lost']} "
              f"hp(both win) {h[0]:+.2f} [{h[1]:+.2f},{h[2]:+.2f}] potions {p[0]:+.3f}")
(OUT / "rules.json").write_text(json.dumps(res, indent=1))
