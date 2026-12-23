"""Matched deck and reward indicators. Only aggregate counts leave the Studio."""
import json
import sys
from pathlib import Path

ROOT = Path("target/f11_eval")
RARE = set(json.loads(Path(__file__).with_name("rare.json").read_text()))
PAIRS = {
    "exhaust": ({"DarkEmbrace", "FeelNoPain"}, {"BurningPact", "TrueGrit", "FiendFire", "SecondWind", "Corruption"}),
    "blood": ({"Rupture"}, {"Hemokinesis", "Bloodletting", "Offering"}),
    "block": ({"BodySlam"}, {"Barricade", "Impervious", "ShrugItOff"}),
    "strength": ({"Inflame", "DemonForm", "Rupture"}, {"SwordBoomerang", "Whirlwind", "TwinStrike"}),
}


def measure(rows, act, seeds):
    by_card = {k: [0, 0] for k in sorted(RARE)}
    opportunities = picks = games = 0
    for row in rows:
        took = False
        for stage, cards, picked in row["offers"]:
            if stage <= act and RARE.intersection(cards):
                for card in RARE.intersection(cards):
                    by_card[card][0] += int(picked == card)
                    by_card[card][1] += 1
                opportunities += 1
                picks += picked in RARE
                took |= picked in RARE
        games += took
    decks = [set(row["decks"][str(act)]) for row in rows if row["seed"] in seeds]
    counts = {name: sum(bool(deck & left and deck & right) for deck in decks)
              for name, (left, right) in PAIRS.items()}
    return dict(n=len(rows), opportunities=opportunities, picks=picks, games=games,
                matched=len(decks), rare2=sum(len(deck & RARE) >= 2 for deck in decks),
                any_pair=sum(any(deck & l and deck & r for l, r in PAIRS.values()) for deck in decks),
                by_card=by_card, **counts)


def summary(r):
    runs = [json.loads((ROOT / f"decks-{j}.json").read_bytes()) for j in (0, r)]
    result = dict(round=r, reference=runs[0]["sha"], sha=runs[1]["sha"], acts={})
    for act in (1, 2, 3):
        levels = result["acts"][act] = {}
        for a in (0, 5, 10):
            groups = [[x for x in run["rows"] if x["level"] == a] for run in runs]
            if any(sorted(x["seed"] for x in group) != list(range(48)) for group in groups):
                raise ValueError("incomplete seed panel")
            seeds = set.intersection(*[{x["seed"] for x in group if str(act) in x["decks"]} for group in groups])
            levels[a] = [measure(group, act, seeds) for group in groups]
    return result


if __name__ == "__main__":
    r = int(sys.argv[1])
    tmp = ROOT / f"builds-{r}.tmp"
    tmp.write_text(json.dumps(summary(r), indent=2)+"\n")
    tmp.replace(tmp.with_suffix(".json"))
