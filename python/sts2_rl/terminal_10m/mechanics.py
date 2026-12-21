"""CPU-only F6 policy probes. Synthetic observations, never training targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from .checkpoint import load_weights
from .model import RunTransformer
from .observation import RunEncoder, collate


def template():
    with Combat() as engine:
        state = engine.run_reset("F6K0")
        for _ in range(20):
            if state["phase"] == "combat":
                return state
            state = engine.run_step(0)
    raise RuntimeError("Expected opening combat")


def fight(base, hp, count, reverse=False, *, combo=False, multi=False, incoming=8):
    c = base["combat"]
    strike, defend = "StrikeIronclad", "DefendIronclad"
    cards = {h["kind"]: h for h in c["hand"]}
    hand = [cards[strike], cards[defend]]
    if combo:
        hand.append(next(h for h in c["hand"] if h["kind"] == strike and h != cards[strike]))
    if reverse:
        hand.reverse()
    enemies = [dict(c["enemies"][1], hp=hp)]
    if multi:
        enemies.append(dict(c["enemies"][0], hp=6))
    enemies = [dict(e, block=0, powers=[], intents=[dict(kind="Attack", attack=[incoming, 1])])
               for e in enemies]
    actions = [dict(type="play", slot=i, card_id=h["id"], preview=h["preview"], target=t)
               for i, h in enumerate(hand)
               for t in ([e["id"] for e in enemies] if h["kind"] == strike else [None])]
    if reverse and multi:
        actions[-2:] = actions[-2:][::-1]
    plays = 1 if combo else 2
    discard = [strike] * count + [defend] * (plays - count)
    draw = c["deck"].copy()
    for name in discard + [h["kind"] for h in hand]:
        draw.remove(name)
    combat = dict(c, player=dict(c["player"], hp=5, powers=[], block=0),
                  enemies=enemies, energy=3-plays, plays_this_turn=plays,
                  hand=hand, actions=actions + [dict(type="end")], potions=[],
                  draw_count=len(draw), draw_pile=draw, discard_count=plays,
                  discard_pile=discard, relics=["BurningBlood", "Kusarigama"])
    return dict(base, combat=combat, hp=5, potions=[], potions_held=0,
                relics=[base["relics"][0], dict(kind="Kusarigama", id="KUSARIGAMA")],
                relic_display=[[None, "Normal", False], display(count)])


def display(count):
    return [count, "Active" if count == 2 else "Normal", False]


def shop(base, reverse, price, cheap):
    offers = ["Kusarigama", "Vajra"]
    if reverse:
        offers.reverse()
    deck = base["deck"]
    card = dict(next(c for c in deck if c["kind"] == "StrikeIronclad"),
                kind="Anger" if cheap else "Uppercut", id="ANGER" if cheap else "UPPERCUT",
                cost=0 if cheap else 2)
    return dict(base, combat=None, phase="shop", deck=deck + [card]*3, gold=300,
                relics=base["relics"][:1], relic_display=base["relic_display"][:1],
                act_floor=8, total_floor=8,
                actions=[dict(type="buy_relic", index=i, price=price, kind=k, id=k.upper())
                         for i, k in enumerate(offers)] + [dict(type="proceed")])


def cases(base):
    # Keep every other feature (including piles) identical within each pair.
    # Counterfactual display changes deliberately break correlations with history.
    for rev in (False, True):
        for dmg in (8, 9):
            for name, hps, counts in [
                ("single", range(1, 21), range(3)),
                ("combo", range(13, 19), range(2)),
                ("multi", range(7, 13), (0, 2)),
            ]:
                for hp in hps:
                    s = fight(base, hp, max(counts), rev, combo=name == "combo",
                              multi=name == "multi", incoming=dmg)
                    index = next(i for i, a in enumerate(s["combat"]["actions"])
                                 if a.get("target") == s["combat"]["enemies"][0]["id"])
                    for n in counts:
                        paired = dict(s, relic_display=[s["relic_display"][0], display(n)])
                        yield (name, hp, n), paired, index
                        if name == "single":
                            combat = dict(s["combat"], player=dict(s["combat"]["player"], hp=30))
                            yield ("safe", hp, n), dict(paired, combat=combat, hp=30), index
    for reverse in (False, True):
        for cheap in (False, True):
            for price in (160, 200, 250):
                yield ("shop", "Kusarigama", int(cheap)), shop(base, reverse, price, cheap), int(reverse)


@torch.inference_mode()
def probe(model, encoder, base):
    samples = list(cases(base))
    data = {}
    for offset in range(0, len(samples), 32):
        batch = samples[offset:offset+32]
        obs = [encoder.encode(s) for _, s, _ in batch]
        policy = model(collate(obs, torch.device("cpu")))[0]
        for (key, _, i), p in zip(batch, policy.probs.numpy(), strict=True):
            indices = [0, 2] if key[0] == "combo" else [i]
            best = int(p.argmax())
            defense = float(best == 1-i) if key[0] == "single" else 0.
            data.setdefault(key, []).append([float(p[indices].sum()), float(best in indices), defense])

    def mean(name, keys, n):
        p, greedy, _ = np.mean([row for k in keys for row in data[name, k, n]], axis=0)
        return dict(probability=float(p), greedy=float(greedy))

    # Forced survival: a Strike is correct iff it wins now. Otherwise Defend.
    def accuracy(n):
        values = []
        for h in range(1, 21):
            for p, greedy, defense in data["single", h, n]:
                values.append(greedy if h <= (12 if n == 2 else 6) else defense)
        return float(np.mean(values))

    return dict(survival_accuracy=[accuracy(n) for n in range(3)],
                curve=[dict(hp=h, strike=[mean("single", [h], n) for n in range(3)],
                            safe=[mean("safe", [h], n) for n in range(3)])
                       for h in range(1, 21)],
                bonus_window=[mean("single", range(7, 13), n) for n in range(3)],
                above_window=[mean("single", range(13, 21), n) for n in range(3)],
                combo=[mean("combo", range(13, 19), n) for n in (0, 1)],
                multi=[mean("multi", range(7, 13), n) for n in (0, 2)],
                buy=[mean("shop", ["Kusarigama"], n) for n in (0, 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    version = torch.load(args.checkpoint, weights_only=True, map_location="meta").get("input_version", 1)
    encoder = RunEncoder(f6=True, event_offers=version == 3)
    model = RunTransformer(encoder, num_value_heads=5, value_logits=True)
    load_weights(args.checkpoint, model)
    result = probe(model.eval(), encoder, template())
    result.update(checkpoint=args.checkpoint.name,
                  sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2))
    tmp.replace(args.out)
    print(args.checkpoint.name, result["bonus_window"])


if __name__ == "__main__":
    main()
