"""Run paired observation probes against two independent panels of action logs.

Use python -m sts2_rl.terminal_10m.skill_history LOG_ROOT with PYTHONPATH=python.
LOG_ROOT contains behavior_f2 and behavior_holdout. Only unedited actions are
sent to the simulator. Output arrays contain n, mean A, mean B, B-A and the
paired bootstrap limits in percent or percentage points.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from . import checkpoint
from .env import legal_actions
from .lineage_probe import ANCESTORS, variants
from .model import RunTransformer
from .observation import RunEncoder, collate

PANELS = (("behavior_f2", "R1220", 0), ("behavior_holdout", "R980", 10000))
SIZE = 96
DRAFT = {
    "strike": ("TwinStrike", "IronWave", "Inferno", "Hellraiser"),
    "multi": ("Conflagration", "IronWave", "Headbutt", "FightMe"),
    "copy": ("Anger", "IronWave", "Headbutt", "Anger"),
    "power": ("Inflame", "IronWave", "Inferno", "Inflame"),
}


def panel(root, folder, stage, offset):
    keys = {f"FBEHAV{i}" for i in range(offset, offset + SIZE)}
    for path in sorted((root / folder).glob("*.jsonl")):
        with path.open() as stream:
            for line in stream:
                (label, key), outcome, _, log = json.loads(line)
                if label == stage and key in keys:
                    keys.remove(key)
                    yield key, outcome, log
    if keys:
        raise ValueError(f"Missing {len(keys)} maps in {folder}")


def catalog(logs):
    cards = {}
    for _, _, log in logs:
        for event in log:
            if event[0] == "rewards":
                for action in event[6]:
                    card = action.get("card")
                    if card and not card["upgraded"]:
                        cards[card["kind"]] = card
    return cards


def draft(state, cards):
    """Fix two reward candidates and skip. Rotate order across maps."""
    for name, (target, rival, a, b) in DRAFT.items():
        pair = [target, rival]
        if state["total_floor"] % 2:
            pair.reverse()
        actions = [dict(type="pick_card", card=cards[c], card_index=i, reward_index=0)
                   for i, c in enumerate(pair)]
        actions.append(dict(type="skip_reward", reward_kind="card", reward_index=0))
        for added in (a, b):
            yield name, [pair.index(target)], dict(state, actions=actions,
                                                   deck=state["deck"] + [cards[added]])


def combat(state, seen):
    fight = state["combat"]
    actions = fight["actions"]
    potion = [i for i, a in enumerate(actions) if a["type"] == "potion"]
    room = fight["room"]
    if potion and fight["round"] == 1 and room in ("Monster", "Boss"):
        name = "ordinary" if room == "Monster" else "final"
        if name not in seen and (name == "ordinary" or state["act_index"] == 2):
            seen.add(name)
            for turn in (1, 3):
                yield name, potion, dict(state, combat=dict(fight, round=turn))
    if len(fight["enemies"]) != 1:
        return
    enemy = fight["enemies"][0]
    if ("lethal" not in seen and fight["energy"] == 1 and not enemy["block"]
            and not fight["player"]["block"] and enemy["hp"] > 6):
        kinds = {c["id"]: c["kind"] for c in fight["hand"]}
        playable = [(i, kinds.get(a["card_id"]), a["preview"])
                    for i, a in enumerate(actions) if a["type"] == "play"]
        strikes = [i for i, k, p in playable if k == "StrikeIronclad" and p["damage"] == 6]
        blocks = [i for i, k, p in playable if k == "DefendIronclad" and p["block"] == 5]
        if strikes and blocks and len(strikes) + len(blocks) == len(playable):
            seen.add("lethal")
            for hp, damage, name, idx in [(7, 0, "last", blocks), (7, 12, "last", blocks),
                                          (7, 12, "lethal", strikes), (6, 12, "lethal", strikes)]:
                intent = (dict(kind="Attack", attack=[damage, 1]) if damage
                          else dict(kind="DebuffStrong", attack=None))
                edited = dict(enemy, hp=hp, intents=[intent])
                yield name, idx, dict(state, combat=dict(fight, enemies=[edited]))
    if "guard" in seen:
        return
    plays = [(i, a["preview"]) for i, a in enumerate(actions) if a["type"] == "play"]
    guard = [i for i, p in plays if p["block"] > 0]
    if not guard or not any(p["damage"] > 0 for _, p in plays):
        return
    seen.add("guard")
    for intent in (dict(kind="DebuffStrong", attack=None), dict(kind="Attack", attack=[18, 1])):
        enemy = dict(fight["enemies"][0], intents=[intent])
        yield "guard", guard, dict(state, combat=dict(fight, enemies=[enemy]))


def collect(engine, key, outcome, log, cards):
    state = engine.run_reset(key)
    seen = set()
    for j in log[0][1]:
        if state["act_index"] == 0:
            for name, indices, edited in variants(state, seen):
                if name.startswith(("heal70", "Elite", "Shop")):
                    yield name.split("_")[0].rstrip("0123456789"), indices, edited
        if state["phase"] == "combat":
            yield from combat(state, seen)
        if (state["phase"] == "rewards" and "draft" not in seen
                and state["total_floor"] >= 7
                and any(a["type"] == "pick_card" for a in legal_actions(state))):
            seen.add("draft")
            yield from draft(state, cards)
        state = engine.run_step(j)
    if state["phase"] != outcome:
        raise ValueError(f"Replay failed for {key}")


def batches(root, encoder):
    groups = defaultdict(list)
    with Combat() as engine:
        for folder, stage, offset in PANELS:
            logs = list(panel(root, folder, stage, offset))
            cards = catalog(logs)
            for key, outcome, log in logs:
                for name, idx, state in collect(engine, key, outcome, log, cards):
                    groups[stage, name].append((key, idx, encoder.encode(state)))
    for (stage, name), rows in groups.items():
        keys = [k for k, _, _ in rows]
        assert keys[::2] == keys[1::2] and len(set(keys)) * 2 == len(keys)
        for i in range(0, len(rows), 96):
            batch = rows[i:i + 96]
            yield stage, name, [x[1] for x in batch], collate([x[2] for x in batch], torch.device("cpu"))


def summarize(values):
    pairs = np.asarray(values).reshape(-1, 2) * 100
    delta = pairs[:, 1] - pairs[:, 0]
    draws = np.random.default_rng(1757).choice(delta, (5000, len(delta)))
    limits = np.quantile(draws.mean(1), [.025, .975])
    return [len(pairs), *np.round([*pairs.mean(0), delta.mean(), *limits], 3).tolist()]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("target"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    encoder = RunEncoder()
    tests = list(batches(args.logs, encoder))
    stages = {name: (folder, f"tier-{n:03}.pt") for name, (folder, n) in ANCESTORS.items()}
    rounds = [0, 20, 60, 100, 200, 300, 400, 500, 580, 600, 700, 750, 800, 900, 960, 980,
              1000, 1100, 1200, 1220, 1300, 1400, 1500, 1600, 1700, 1757]
    for n in rounds:
        filename = {0: "initial.pt", 750: "milestone-750.pt"}.get(n, f"tier-{n:03}.pt")
        stages[f"R{n}"] = ("f5", filename)
    for label, (folder, filename) in stages.items():
        model = RunTransformer(encoder, num_value_heads=5 if folder == "f5" else 1).eval()
        checkpoint.load_weights(args.weights / f"terminal_10m_{folder}" / filename, model)
        scores = defaultdict(list)
        for stage, name, indices, batch in tests:
            p = model(batch)[0].probs.tolist()
            scores[stage, name].extend(sum(row[i] for i in idx)
                                       for row, idx in zip(p, indices, strict=True))
        print(json.dumps([label, {s: {n: summarize(v) for (t, n), v in scores.items() if t == s}
                                  for _, s, _ in PANELS}]), flush=True)


if __name__ == "__main__":
    main()
