"""Cross-check recorded F6/F7 tensors against live snapshots, without running the model."""
import json
import sys
from collections import Counter
from math import isclose

from sts2_rl.stage4 import protocol
from sts2_rl.terminal_10m.observation import RunEncoder


def conversions(before, after):
    """Count possible base-to-upgraded replacements by kind, excluding pure additions."""
    removed, added = before - after, after - before
    return sum(min(n, added[k, True]) for (k, up), n in removed.items() if not up)


def decisions(lines):
    snapshot = inputs = None
    for line in lines:
        if not line.endswith("\n"):  # Writer can still be appending.
            break
        r = json.loads(line)
        if "snapshot" in r:
            snapshot, inputs = r["snapshot"], None
        elif "inputs" in r:
            inputs = r
        elif "indices" in r and inputs and snapshot:
            yield snapshot, inputs["phase"], inputs["inputs"], r["indices"]
            inputs = None


def audit(paths):
    encoder = RunEncoder(f6=True, inputs_v2=True)
    legacy = RunEncoder(f6=True, inputs_v2=False)
    p = encoder.combat.protocol
    reward = encoder.combat.action_feat_dim + sum(map(len, (
        protocol.MACRO_ACTION_TYPES, protocol.MAP_POINT_TYPES, protocol.REST_KINDS)))
    upgrade = reward + sum(map(len, (
        protocol.REWARD_KINDS, protocol.SELECT_PURPOSES, p.card_type_to_idx))) + 1
    counts, issues = Counter(), Counter()

    def check(key, actual, expected):
        if not isclose(actual, expected, abs_tol=1e-6):
            issues[key] += 1
            if issues[key] <= 3:
                print(path, s.get("floor"), key, actual, "expected", expected)

    def card_check(group, card, i, col):
        counts[group] += 1
        kind = card["kind"]
        if kind not in p.card_to_idx:
            issues["unknown card " + kind] += 1
        check(group + " kind", t[group]["ids"][0][i], p.card_to_idx.get(kind, 1))
        check(group + " upgraded", t[group]["features"][i][col], card["upgraded"] > 0)
        # Wither.Title appends a fake damage level even though MaxUpgradeLevel is zero.
        if "label" in card and kind != "Wither":
            check("title vs level", "+" in card["label"], card["upgraded"] > 0)

    for path in paths:
        previous = None
        with open(path) as stream:
            for s, phase, t, indices in decisions(stream):
                counts["decisions"] += 1
                run = s["run"]
                deck = run["deck"]
                current = Counter((c["kind"], c["upgraded"] > 0) for c in deck)
                if previous and run["total_floor"] >= floor:
                    changed = conversions(previous, current)
                    if changed > 1:
                        check("multiple possible upgrades", changed, 1)
                previous, floor = current, run["total_floor"]
                size = max(1, len(deck))
                up = sum(c["upgraded"] > 0 for c in deck)
                if deck and up == size:
                    issues["fully upgraded deck"] += 1
                width = len(t["run"]["features"][0])
                if width == legacy.groups["run"][0]:
                    p = legacy.combat.protocol
                elif width == encoder.groups["run"][0]:
                    p = encoder.combat.protocol
                else:
                    raise ValueError(f"Unexpected run width {width}")
                # v2 places new deck bins after every legacy run feature.
                offset = legacy.macro.s7c_state_dim
                for col, expected in {3: run["hp"]/100, 4: run["max_hp"]/100,
                                      6: min(5, run["gold"]/250), 9: len(run["relics"])/20,
                                      10: len(deck)/30, 15: up/size, offset: up/size,
                                      offset+1: sum(c["upgradable"] for c in deck)/size}.items():
                    check(f"run[{col}]", t["run"]["features"][0][col], expected)
                if phase == "combat":
                    v = s.get("combat_view") or s
                    player, n = v["player"], p.norm
                    hand = v["hand"]
                    check("hand size", len(t["hand"]["features"]), len(hand))
                    for i, c in enumerate(hand):
                        card_check("hand", c, i, 2)
                    for col, expected in {1: player["hp"]/n["hp_scale"],
                                          4: player["block"]/n["block_scale"],
                                          5: v["energy"]/n["energy_scale"]}.items():
                        check(f"combat[{col}]", t["combat"]["features"][0][col], expected)
                    for i, name in enumerate(("draw", "discard", "exhaust"), 7):
                        count = v[name + "_count"]
                        check(name, len(v[name + "_pile"]), count)
                        check(name + " tensor", t["combat"]["features"][0][i], count/n["pile_scale"])
                check("rows", len(t["action"]["features"]), len(indices))
                if phase in ("event", "ancient"):
                    for event in s["actions"]:
                        if event["type"] == "event":
                            meta = event.get("features") or {}
                            if "ancient" in meta or event["kind"].startswith("HUNGRY_FOR_MUSHROOMS."):
                                check("event phase", phase == "ancient", meta.get("ancient", False))
                                break
                for i, j in enumerate(indices):
                    a = s["actions"][j]
                    f = a.get("features") or {}
                    card = f.get("card")
                    row = t["action"]["features"][i]
                    if a["type"] == "play":
                        slot = a["slot"]
                        card = hand[slot]
                        check("slot", a["card_id"], card["id"])
                        check("instance", t["action"]["ids"][-1][i], t["hand"]["ids"][-1][slot])
                    if a.get("kind") == "SpecialCardReward":
                        check("special reward", row[reward + protocol.REWARD_KINDS.index("special_card")], 1)
                        check("returned card present", bool(card), True)
                    if card:
                        card_check("action", card, i, 10 if phase == "combat" else upgrade)
                        if phase != "combat":
                            counts["macro cards"] += 1
                            check("upgradable", row[upgrade+1], card["upgradable"])
    print(dict(counts), dict(issues))
    return issues


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Supply one or more audit_live_coach JSONL paths")
    sys.exit(int(bool(audit(sys.argv[1:]))))
