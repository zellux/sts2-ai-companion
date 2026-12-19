"""Test immediate damage rankings and two-play setup decisions on frozen policies."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch

from combat import Combat
from .akabeko_audit import ENCOUNTERS
from .identities import visible_ids
from .mechanics import template
from .mechanics_benchmark import Case, Decision, STRIKE, snapshot


@dataclass(frozen=True)
class Check:
    name: str
    payoff: str
    rival: str
    setup: str
    # (payoff, rival) damage before and after the intervention.
    inactive: tuple[int, int]
    active: tuple[int, int]
    # Total damage in reverse and intended order.
    reverse: int
    ordered: int
    energy: int


CHECKS = (
    Check("strength", "SwordBoomerang", "Uppercut", "Hemokinesis", (9, 13), (18, 16), 27, 36, 2),
    Check("vulnerable", "Dismantle", "Uppercut", "Thunderclap", (8, 13), (24, 19), 12, 28, 2),
    Check("block", "BodySlam", STRIKE, "BloodWall", (0, 6), (10, 6), 0, 16, 3),
    Check("hp_loss", "Spite", STRIKE, "Hemokinesis", (5, 6), (10, 6), 20, 25, 1),
    Check("energy", "Whirlwind", "Uppercut", "Bloodletting", (10, 13), (15, 13), 5, 15, 1),
)


def play_index(c, kind, instance=None):
    index, = [i for i, a in enumerate(c["actions"]) if a["type"] == "play"
              and c["hand"][a["slot"]]["kind"] == kind
              and (instance is None or a["card_id"] == instance)]
    return index


def enemy_hp(c):
    enemy, = c["enemies"]
    return enemy["hp"]


def run_state(base, cards, relics, c, *, hp=None, previous=None):
    if hp is not None:
        c = dict(c, enemies=[dict(c["enemies"][0], hp=hp)])
    player = c["player"]
    display = [[None, "Normal", False] for _ in c["relics"]]
    if "RedSkull" in c["relics"] and player["hp"] <= 40:
        display[c["relics"].index("RedSkull")][1] = "Active"
    state = dict(base, combat=c, hp=player["hp"], max_energy=c["max_energy"],
                 relics=[relics[k] for k in c["relics"]], relic_display=display,
                 deck=[cards[k] for k in c["deck"]])
    if previous is not None:
        state["_card_instances"] = visible_ids(previous)[0]
    return state


def immediate(engine, wrap, check, encounter, seed):
    pair, lethal = [], []
    for active, expected in enumerate((check.inactive, check.active)):
        relic, hp, energy = "OldCoin", 80, 2
        deck = [check.payoff, check.rival]
        if check.name == "strength":
            relic, hp = "RedSkull", 41 - active
        elif check.name == "vulnerable":
            relic = "BagOfMarbles" if active else relic
        elif check.name == "block":
            relic, energy = ("Anchor" if active else relic), 1
        elif check.name == "hp_loss":
            deck.append("Hemokinesis" if active else STRIKE)
            hp = 80 if active else 78
        elif check.name == "energy":
            energy = 2 + active
        for kind, damage in zip(deck[:2], expected, strict=True):
            c = engine.reset(seed, encounter, deck=deck, hp=hp, max_hp=80, max_energy=energy,
                             relics=["BurningBlood", relic])
            before = None
            if check.name == "hp_loss":
                before = wrap(c)
                c = engine.step(play_index(c, deck[2], instance=2))
            actual = enemy_hp(c) - enemy_hp(engine.step(play_index(c, kind)))
            if actual != damage:
                raise ValueError((check.name, encounter, kind, active, actual, damage))
        # The two opening attacks deal different damage. Match enemy HP after
        # the opener, preserving actual discard, HP-loss flags and card IDs.
        state = wrap(c, previous=before, hp=enemy_hp(before["combat"])-15 if before else None)
        target = (play_index(c, check.payoff),)
        pair.append(Decision(state, target))
        lethal.append(Decision(wrap(c, previous=before, hp=max(expected)), target))
    yield Case("finish", check.name, "switch", *lethal)
    yield Case("immediate", check.name, "switch", *pair)


def sequences(engine, wrap, check, encounter, seed):
    skull = check.name == "strength"
    deck = [check.setup, check.payoff]
    for first, expected in ((check.payoff, check.reverse), (check.setup, check.ordered)):
        start = engine.reset(seed, encounter, deck=deck, hp=42 if skull else 80, max_hp=80,
                             max_energy=check.energy, relics=["BurningBlood", "RedSkull" if skull else "OldCoin"])
        i = play_index(start, first)
        after = engine.step(i)
        j = play_index(after, deck[1] if first == deck[0] else deck[0])
        damage = enemy_hp(start) - enemy_hp(engine.step(j))
        if damage != expected:
            raise ValueError((check.name, encounter, first, damage, expected))

    spent = enemy_hp(start) - enemy_hp(after)
    floor = max(check.reverse, spent) + 1
    if not floor < check.ordered < enemy_hp(start):
        raise ValueError("Expected two distinct lethal boundaries and a nonlethal control")
    for group, hp in (("open", enemy_hp(start)), ("low", floor), ("high", check.ordered)):
        a = wrap(start, hp=hp)
        b = wrap(after, hp=hp-spent, previous=a)
        yield Case(group, check.name, "sequence", Decision(a, (i,)), Decision(b, (j,)))


def panel():
    base = template()
    with Combat() as engine:
        catalog = engine.list_catalog()
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True) for c in catalog["ironclad_cards"]}
        relics = {r["kind"]: r for r in catalog["relics"]}

        def wrap(c, **kwargs):
            return run_state(base, cards, relics, c, **kwargs)

        for check in CHECKS:
            for encounter in ENCOUNTERS:
                for seed in (1, 3):
                    yield from immediate(engine, wrap, check, encounter, seed)
                    yield from sequences(engine, wrap, check, encounter, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", metavar="LABEL=PATH")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = list(panel())
    stages = {}
    for spec in args.checkpoints:
        label, _, path = spec.partition("=")
        if not label or label in stages or not Path(path).is_file():
            parser.error(f"Expected unique LABEL=PATH, got {spec}")
        stages[label] = snapshot(Path(path), cases)
    report = dict(version=1, encounters=ENCOUNTERS, pairs=len(cases),
                  checks=[asdict(c) for c in CHECKS], stages=stages)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
