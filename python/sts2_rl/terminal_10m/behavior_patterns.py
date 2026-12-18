"""Summarize matched behavior_collect JSONL logs. Pass one directory per panel."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def reduce_run(outcome, log):
    hits, totals = Counter(), Counter()
    fights, shops = defaultdict(list), defaultdict(list)

    def count(key, value):
        hits[key] += int(value)
        totals[key] += 1

    count("win", outcome == "victory")
    count("reach", any(z[0] == "boss" for z in log))
    count("act3", any(z[0] == "ancient" and z[1] == 2 for z in log))
    for z in log:
        phase = z[0]
        if phase == "combat":
            fights[tuple(z[1:4])].append(z)
            continue
        if phase not in ("map", "rest_site", "shop", "rewards"):
            continue
        _, act, floor, hp, maximum, _, options, index = z
        chosen = options[index]
        action = chosen["type"]
        suffix = str(act + 1)
        if phase == "shop":
            shops[act, floor].append((options, chosen))
        if action == "choose_node":
            nodes = [a for a in options if a["type"] == action]
            if len(nodes) != 2:
                continue
            types = {a["point_type"] for a in nodes}
            if act == 0 and types == {"Elite", "Monster"}:
                count("eliteVsMonster", chosen["point_type"] == "Elite")
            if act == 0 and types == {"Elite", "Unknown"}:
                count("eliteVsUnknown", chosen["point_type"] == "Elite")
            if len(types) == 1:
                for field, key in (("shops_4", "shopAhead"), ("rests_4", "restAhead")):
                    if sum(a["lookahead"][field] > 0 for a in nodes) == 1:
                        count(key, chosen["lookahead"][field] > 0)
        if action == "rest_option" and chosen["kind"] in ("HEAL", "SMITH"):
            if {"HEAL", "SMITH"} <= {a.get("kind") for a in options}:
                count(f"rest{10 * hp // maximum}", chosen["kind"] == "HEAL")
        if phase == "rewards":
            menus = defaultdict(list)
            for opt in options:
                if opt["type"] == "pick_card":
                    menus[opt["reward_index"]].append(opt["card"])
            for idx, cards in menus.items():
                # Proceed closes every remaining offer, including unclaimed cards.
                if action != "proceed" and not (
                    chosen.get("reward_index") == idx
                    and (action == "pick_card" or chosen.get("reward_kind") == "card")
                ):
                    continue
                skipped = action != "pick_card"
                count("skipAct" + suffix, skipped)
                if act == 0:
                    attack = any(c["card_type"] == "Attack" for c in cards)
                    count("withAttack" if attack else "noAttack", skipped)
                if skipped:
                    count("leaveMenu", action == "proceed")

    for (act, _), events in shops.items():
        suffix = str(act + 1)
        buys = [a for _, a in events if a["type"].startswith("buy_")]
        initial = {a["type"] for a in events[0][0]}
        if buys and {"buy_card", "buy_relic"} <= initial:
            count("relicFirst" + suffix, buys[0]["type"] == "buy_relic")
        for kind in ("buy_card", "buy_potion", "buy_relic"):
            if any(a["type"] == kind for opts, _ in events for a in opts):
                count(kind + suffix, any(a["type"] == kind for a in buys))
        for a in buys:
            if act == 0 and a["type"] == "buy_card":
                count("shopAttack", a["card"]["card_type"] == "Attack")

    for (act, _, room), rows in fights.items():
        actions = [r[5] for r in rows]
        if room == "Monster" and any(r[6] for r in rows):
            count(f"stockUse{rows[0][4]}", "potion" in actions)
        if room in ("Monster", "Boss") and "potion" in actions:
            first_end = actions.index("end") if "end" in actions else len(actions)
            if any(r[6] for r in rows[:first_end]):
                count(f"open{room}{act + 1}", actions.index("potion") < first_end)
    return {key: (hits[key], n) for key, n in totals.items()}


def summarize(root):
    runs = defaultdict(dict)
    for path in sorted(root.glob("*.jsonl")):
        with path.open() as source:
            for line in source:
                (stage, seed), outcome, _, log = json.loads(line)
                if seed in runs[stage] or outcome not in ("victory", "game_over"):
                    raise ValueError((stage, seed, outcome))
                runs[stage][seed] = reduce_run(outcome, log)
    if not runs or len({frozenset(v) for v in runs.values()}) != 1:
        raise ValueError("Expected a nonempty panel with matching maps")
    seeds = sorted(next(iter(runs.values())))
    keys = sorted({k for stage in runs.values() for row in stage.values() for k in row})
    result = {"maps": len(seeds), "counts": {}}
    for label, stage in runs.items():
        result["counts"][label] = {
            key: np.sum([stage[s].get(key, (0, 0)) for s in seeds], axis=0).tolist()
            for key in keys
        }
    if {"R960", "R1220"} <= runs.keys():
        # Sample whole paired maps so repeat visits to shops/fights stay together.
        draws = np.random.default_rng(74).integers(len(seeds), size=(10000, len(seeds)))
        weights = np.array([np.bincount(row, minlength=len(seeds)) for row in draws])
        intervals = {}
        for key in keys:
            samples = []
            for label in ("R960", "R1220"):
                rows = np.array([runs[label][s].get(key, (0, 0)) for s in seeds])
                if np.count_nonzero(rows[:, 1]) < 30:
                    break
                h, n = (weights @ rows).T
                samples.append(h / n)
            if len(samples) == 2:
                diff = 100 * (samples[1] - samples[0])
                intervals[key] = np.percentile(diff, [2.5, 97.5]).round(2).tolist()
        result["r1220_minus_r960_pp95"] = intervals
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(p) for p in args.panels], indent=2))
