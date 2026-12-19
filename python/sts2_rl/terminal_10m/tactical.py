"""STS2 Ironclad Bench. Offline, single-turn, greedy."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from combat import Combat
from .identities import visible_ids
from .mechanics import template
from .mechanics_benchmark import snapshot
from .observation import collate

PAIRS = [("C01", "C02"), ("C03", "C04"), ("C05", "C06"), ("C09", "C10"),
         ("C11", "C12"), ("C19", "C20"), ("C21", "C22"), ("C23", "C24")]
KINDS = {"Strike": "StrikeIronclad", "Defend": "DefendIronclad"}


def fixtures():
    return [json.loads(line) for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines()]


def name(card):
    return card["kind"].removesuffix("Ironclad") + "+" * card["upgraded"]


def labels(c, multi):
    for a, child in zip(c["actions"], c["children"], strict=True):
        if a["type"] == "end":
            yield "END"
        elif a["type"] == "choose_pick":
            yield ":" + name(a["card"])
        elif a["type"] == "play":
            label = name(c["hand"][a["slot"]])
            if multi and a["target"] is not None:
                label += "@" + {1: "A", 2: "B"}[a["target"]]
            # The engine auto-selects the sole discard card.
            if label == "Headbutt" and child["status"] == "play" and c["discard_count"] == 1:
                label += ":" + c["discard_pile"][0].removesuffix("Ironclad")
            yield label
        else:
            raise ValueError(a)


def append(path, label):
    if label.startswith(":"):
        return path[:-1] + (path[-1] + label,)
    return path + (label,)


def enemy_phase(player, enemies, incoming):
    """Resolve the fixture intents in order. Return survival and full clear."""
    hp, block = player["hp"], player["block"]
    reflect = dict(player["powers"]).get("FlameBarrier", 0)
    clear = True
    for enemy in enemies:
        remaining = enemy["hp"]
        damage, hits = incoming[enemy["id"]]
        for _ in range(hits):
            if remaining <= 0:
                break
            absorbed = min(block, damage)
            block -= absorbed
            hp -= damage - absorbed
            if hp <= 0:
                return False, False
            remaining -= reflect  # Even a fully blocked hit triggers retaliation.
        clear &= remaining <= 0
    return True, clear


def intents(case):
    return {i: [e["attack"], e.get("hits", 1)] for i, e in enumerate(case["enemies"], 1)}


def answer_key(root, case):
    """All stop points and terminal nodes, including mandatory pick decisions."""
    incoming = intents(case)
    by_goal = defaultdict(list)
    damage = {}
    initial = sum(e["hp"] for e in root["enemies"])

    def visit(c, path, indices):
        if c["status"] == "lost" or c["player"]["hp"] <= 0:
            return
        if c["status"] != "decision":
            route = indices
            if c["status"] == "play":
                route += (next(i for i, a in enumerate(c["actions"]) if a["type"] == "end"),)
            damage[route] = initial - sum(e["hp"] for e in c["enemies"])
            by_goal["max_damage"].append((path, route))
            if c["status"] == "won":
                by_goal["kill_now"].append((path, route))
            safe, clear = enemy_phase(c["player"], c["enemies"], incoming)
            if clear:
                by_goal["clear_by_next_turn"].append((path, route))
            if safe:
                by_goal["survive"].append((path, route))
        for i, label in enumerate(labels(c, len(incoming) > 1)):
            if label != "END":
                visit(c["children"][i], append(path, label), indices + (i,))

    visit(root, (), ())
    goal = case["task"]
    if goal == "tactics":
        goal = next((k for k in ("kill_now", "survive") if by_goal[k]), "unavoidable_loss")
    best = max(damage.values())
    solutions = [(p, r) for p, r in by_goal[goal] if goal != "max_damage" or damage[r] == best]
    if goal == "safe_damage":
        safe = by_goal["survive"]
        best = max((damage[r] for _, r in safe), default=-1)
        solutions = [(p, r) for p, r in safe if damage[r] == best]
    return goal, best, solutions


def solve(root, case):
    goal, best, solutions = answer_key(root, case)
    paths = sorted({p for p, _ in solutions})
    if (goal, best, paths) != (case["goal"], case["damage"], sorted(map(tuple, case["accepted"]))):
        raise ValueError((case["id"], goal, best, paths))
    return solutions


def panel(cases=None, *, full_tree=False):
    base = template()
    result = {}
    with Combat() as engine:
        catalog = engine.list_catalog()
        cards = {c["kind"]: c for c in catalog["ironclad_cards"]}
        nib = next(x for x in catalog["relics"] if x["kind"] == "PenNib")
        for case in (fixtures() if cases is None else cases):
            if "prefix" in case:
                if full_tree:
                    continue
                node = result[case["start_id"]]
                path = ()
                while path != tuple(case["prefix"]):
                    i, = node["next"]
                    path = append(path, node["labels"][int(i)])
                    node = node["next"][i]
                result[case["id"]] = node
                continue
            hand = [KINDS.get(k, k) for k in case["hand"]]
            root = engine._request(op="tactical_tree", hand=hand, draw=case["draw"],
                                   discard=case["discard"], hp=case["hp"], energy=case["energy"],
                                   enemy_hp=[e["hp"] for e in case["enemies"]],
                                   lost_hp_this_turn=case["lost_hp_this_turn"], pen_nib=case["pen_nib"])
            solutions = [] if full_tree else solve(root, case)
            if not full_tree and not solutions:
                continue
            deck = [dict(cards[h["kind"]], upgraded=h["upgraded"], upgradable=not h["upgraded"])
                    for h in root["hand"]]
            incoming = intents(case)

            def build(c, routes, count, mapping):
                # Never pass the tree, case, goal or a solution mask to the encoder.
                # Strip setup-only relics and the setup play used to deal these piles.
                obs = {k: v for k, v in c.items() if k != "children"}
                obs["deck"] = [x["kind"] for x in deck]
                obs["relics"] = [] if count is None else ["PenNib"]
                obs["plays_this_turn"] -= root["plays_this_turn"]
                obs["cards_drawn_this_combat"] += len(hand) - root["cards_drawn_this_combat"]
                if not case["discard"] and root["discard_pile"] and root["discard_pile"][0] in c["discard_pile"]:
                    obs["discard_pile"] = c["discard_pile"].copy()
                    obs["discard_pile"].remove(root["discard_pile"][0])
                    obs["discard_count"] -= 1
                obs["enemies"] = [
                    dict(e, max_hp=100, intents=[dict(kind="Attack", attack=incoming[e["id"]])])
                    for e in c["enemies"]]
                display = [] if count is None else [[count, "Active" if count == 9 else "Normal", False]]
                state = dict(base, combat=obs, hp=c["player"]["hp"], max_energy=c["max_energy"],
                             deck=deck, relics=[nib] if display else [], relic_display=display,
                             potions=[], potions_held=0, _card_instances=mapping)
                choices = list(labels(c, len(incoming) > 1))
                edges = {}
                for i, child in enumerate(c["children"]):
                    tails = [r[1:] for r in routes if r[0] == i]
                    if not full_tree and not tails and not (child and child["status"] == "decision"):
                        continue
                    if child is None or () in tails:
                        edges[str(i)] = None
                        continue
                    nxt = count
                    a = c["actions"][i]
                    if count is not None and a["type"] == "play" and c["hand"][a["slot"]]["card_type"] == "Attack":
                        nxt = (count + 1) % 10
                    edges[str(i)] = build(child, tails, nxt, visible_ids(state)[0])
                return dict(state=state, labels=choices, next=edges)

            result[case["id"]] = build(root, [r for _, r in solutions], case["pen_nib"], {})
    return result


def grade(case, plays):
    accepted = [tuple(p) for p in case["accepted"]]
    miss = None
    if plays not in accepted:
        miss = next(i for i in range(1, len(plays) + 2)
                    if i > len(plays) or not any(p[:i] == plays[:i] for p in accepted))
    return dict(plays=plays, first=any(p[:1] == plays[:1] for p in accepted), miss=miss)


@torch.inference_mode()
def evaluate(model, encoder, nodes, cases=None):
    rows = {}
    main = []
    for case in fixtures() if cases is None else cases:
        key = case["id"]
        if case["goal"] == "unavoidable_loss":
            continue
        node = nodes[key]
        path = ()
        while node:
            state = node["state"]
            obs = collate([encoder.encode(state)], torch.device("cpu"))
            index = int(model(obs)[0].probs[0].argmax())
            label = node["labels"][index]
            if label != "END":
                path = append(path, label)
            node = node["next"].get(str(index))
        rows[key] = grade(case, path)
        if "prefix" not in case:
            main.append(key)
    passed = {k for k, row in rows.items() if row["miss"] is None}
    return dict(first=sum(rows[k]["first"] for k in main), complete=len(passed.intersection(main)),
                total=len(main), pairs=sum(a in passed and b in passed for a, b in PAIRS), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("checkpoints", nargs="+", metavar="LABEL=PATH")
    args = parser.parse_args()
    nodes = panel()
    stages = {}
    for spec in args.checkpoints:
        label, path = spec.split("=", 1)
        stages[label] = snapshot(Path(path), nodes, evaluator=evaluate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(version=2, pairs=PAIRS, cases=fixtures(), stages=stages),
                                   separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
