"""Matched-map lifecycle estimates. Compute per-map totals before statistical tests."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import false_discovery_control

START = {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH"}
OUT = Path("target/behavior_f2")


def reduce_game(end, pots, log):
    hits = Counter()
    den = Counter()

    def count(name, x, n=1):
        hits[name] += x
        den[name] += n

    def choice(family, items, taken):
        for item in set(items):
            count(family + ":" + item, int(item == taken))

    def deck(family, cards):
        den[family] += 1
        for card in set(cards):
            hits[family + ":" + card] += 1

    used = 0
    encounters = {}
    offers = defaultdict(set)
    bought = defaultdict(set)
    count("win", int(end == "victory"))
    if end == "game_over":
        count("deathStock", int(pots > 0))
    boss = False
    for z in log:
        p = z[0]
        if p == "actions":
            continue
        if p == "deck":
            cards = [c[0] for c in z[1]]
            deck("deck", cards)
            count("deckSize", len(cards))
            count("upgraded", sum(bool(c[2]) for c in z[1]))
            count("starters", sum(c in START for c in cards))
            for ty in ("Attack", "Skill", "Power"):
                count(ty, sum(c[1] == ty for c in z[1]))
            den["pair"] += 1
            for a, b in combinations(sorted(set(cards) - START), 2):
                hits["pair:" + a + "+" + b] += 1
            continue
        if p == "boss":
            boss = True
            count("bossWin", int(end == "victory"))
            count("bossHP", z[2])
            count("bossSize", len(z[4]))
            deck("bossCard", z[4])
            deck("bossRelic", z[5])
            count("bossType:" + z[1], int(end == "victory"))
            for family, items in [("winCard", z[4]), ("winRelic", z[5])]:
                for item in set(items):
                    count(family + ":" + item, int(end == "victory"))
            continue
        act, floor = z[1:3]
        if p == "combat":
            _, _, _, room, stock, action, legal = z
            fight = encounters.setdefault((act, floor), [room, stock, False, 0])
            fight[2] |= legal
            fight[3] += action == "potion"
            used += action == "potion"
            continue
        _, _, _, hp, mx, stock, actions, index = z
        b = actions[index]
        ty = b["type"]
        if ty == "use_potion":
            used += 1
        if p == "rewards":
            groups = defaultdict(list)
            for a in actions:
                if a["type"] == "pick_card":
                    groups[a["reward_index"]].append(a["card"]["id"])
            for idx, cards in groups.items():
                if ty != "proceed" and not (
                    b.get("reward_index") == idx
                    and (ty == "pick_card" or b.get("reward_kind") == "card")
                ):
                    continue
                pick = b["card"]["id"] if ty == "pick_card" else None
                choice("draft", cards, pick)
                choice(f"draft{act + 1}", cards, pick)
                count("skip", int(pick is None))
        if p == "card_select" and b.get("purpose") == "upgrade":
            choice(
                "upgrade",
                [a["card"]["id"] for a in actions if a.get("purpose") == "upgrade"],
                b["card"]["id"],
            )
        if p == "rest_site" and ty == "rest_option" and b["kind"] in ("SMITH", "HEAL"):
            heal = int(b["kind"] == "HEAL")
            count("heal", heal)
            if {"HEAL", "SMITH"} <= {a.get("kind") for a in actions}:
                count("healLow" if 2 * hp <= mx else "healHigh", heal)
                count(f"heal{act + 1}", heal)
        if p == "map" and ty == "choose_node":
            opts = {a["point_type"] for a in actions if a["type"] == ty}
            if "Elite" in opts and len(opts) > 1:
                count(f"elite{act + 1}", int(b["point_type"] == "Elite"))
        if p == "ancient" and ty == "ancient_option":
            choice(
                "ancient",
                [a["relic_id"] for a in actions if a["type"] == ty],
                b["relic_id"],
            )
        if p == "shop":
            offers[floor].update(a["id"] for a in actions if a["type"] == "buy_relic")
            if ty == "buy_relic":
                bought[floor].add(b["id"])
    for floor, items in offers.items():
        for item in items:
            count("shop:" + item, int(item in bought[floor]))
    for (act, floor), (room, stock, legal, total) in encounters.items():
        if legal:
            count("use" + room, int(total > 0))
            count("hold", int(total == 0))
        if room == "Boss":
            count(f"stock{act + 1}", int(stock > 0))
            count(f"potions{act + 1}", stock)
    count("uses", used)
    count("reach", int(boss))
    count("deckReach", int(den["deck"] > 0))
    assert boss or end != "victory"
    return hits, den


def load(root, stages):
    data = {stage: {} for stage in stages}
    for path in sorted(root.glob("*.jsonl")):
        with path.open() as fp:
            for line in fp:
                if not line.endswith("\n"):
                    continue
                (s, k), end, pots, log = json.loads(line)
                if s not in data:
                    continue
                assert k not in data[s]
                data[s][k] = reduce_game(end, pots, log)
    keys = sorted(data[stages[0]])
    assert keys and all(sorted(d) == keys for d in data.values())
    return [[d[k] for k in keys] for d in data.values()]


SHARED = {"deck", "bossCard", "bossRelic", "pair"}
MEANS = {
    "uses",
    "bossHP",
    "bossSize",
    "deckSize",
    "Attack",
    "Skill",
    "Power",
    "starters",
    "upgraded",
    "potions1",
    "potions2",
    "potions3",
}


def summarize(data, stages):
    index = defaultdict(lambda: np.zeros((len(stages), len(data[0])), dtype=np.int16))
    denom = defaultdict(lambda: np.zeros((len(stages), len(data[0])), dtype=np.int16))
    for i, games in enumerate(data):
        for j, (h, d) in enumerate(games):
            for k, v in h.items():
                index[k][i, j] = v
            for k, v in d.items():
                denom[k][i, j] = v
    contrasts = list(zip(stages, stages[1:]))
    for a, b in [("F3a", "F4"), ("F4", "R1220"), ("R700", "R1220"), ("R960", "R1220")]:
        if a in stages and b in stages and (a, b) not in contrasts:
            contrasts.append((a, b))
    comparisons = [(stages.index(a), stages.index(b)) for a, b in contrasts]
    results = {}
    tests = defaultdict(list)
    m = len(data[0])
    for k, h in sorted(index.items()):
        family = k.split(":")[0] if ":" in k else "overall"
        d = denom[family if family in SHARED else k]
        n = d.sum(1)
        y = h.sum(1)
        rates = y / np.maximum(n, 1)
        influence = (h - rates[:, None] * d) / np.maximum(n[:, None], 1)
        results[k] = {"h": y.tolist(), "d": n.tolist(), "sig": {}}
        usable = (d > 0).sum(1) >= 30
        for c, (a, b) in enumerate(comparisons):
            if not (usable[a] and usable[b]):
                continue
            if k not in MEANS and min(y[a] + y[b], n[a] + n[b] - y[a] - y[b]) < 12:
                continue
            delta = rates[b] - rates[a]
            v = influence[b] - influence[a]
            se = float(np.sqrt((v @ v) * m / (m - 1)))
            if se > 0:
                tests[c, family].append(
                    (k, float(2 * ndtr(-abs(delta) / se)), float(delta), se)
                )
    for (c, family), rows in tests.items():
        adj = false_discovery_control([r[1] for r in rows])
        for (k, p, delta, se), q in zip(rows, adj, strict=True):
            if q <= 0.05:
                results[k]["sig"][str(c)] = [
                    round(float(v), 6)
                    for v in (delta, delta - 1.96 * se, delta + 1.96 * se, q)
                ]
    return dict(stages=stages, counts=m, contrasts=contrasts, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=OUT)
    ap.add_argument("stages", nargs="+")
    args = ap.parse_args()
    result = summarize(load(args.root, args.stages), args.stages)
    (args.root / "stats.json").write_text(json.dumps(result, separators=(",", ":")))
