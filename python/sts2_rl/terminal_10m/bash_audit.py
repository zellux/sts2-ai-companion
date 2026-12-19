"""Separate Bash setup competence from adapting the two-play order to Akabeko."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from combat import Combat
from .akabeko_audit import ENCOUNTERS
from .combo_audit import enemy_hp, play_index, run_state
from .mechanics import template
from .mechanics_benchmark import Case, Decision, snapshot

FOES = ("NIBBITS_WEAK", *ENCOUNTERS)
DECK = ["TwinStrike", "Bash"]
# Expected total damage indexed by first play, verified for both hand orders.
DAMAGE = {"plain": {"Bash": 22, "TwinStrike": 18},
          "akabeko": {"Bash": 30, "TwinStrike": 34}}


def panel():
    base = template()
    with Combat() as engine:
        catalog = engine.list_catalog()
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True) for c in catalog["ironclad_cards"]}
        relics = {r["kind"]: r for r in catalog["relics"]}
        for foe in FOES:
            for seed in (1, 3):
                for arm, expected in DAMAGE.items():
                    owned = ["BurningBlood"] + (["Akabeko"] if arm == "akabeko" else [])
                    paths = {}
                    for first, second in (DECK, DECK[::-1]):
                        start = engine.reset(seed, foe, deck=DECK, relics=owned, max_energy=3)
                        i = play_index(start, first)
                        after = engine.step(i)
                        j = play_index(after, second)
                        damage = enemy_hp(start) - enemy_hp(engine.step(j))
                        if damage != expected[first] or damage >= enemy_hp(start):
                            raise ValueError((foe, arm, first, damage))
                        paths[first] = start, i, after, j
                    start, i, after, j = paths[max(expected, key=expected.get)]
                    spent = enemy_hp(start) - enemy_hp(after)
                    # Match on identical HP wherever both first plays leave a
                    # live enemy. Only the plain arm can need two plays at 19–22.
                    levels = [enemy_hp(start), *range(31, 35)]
                    if arm == "plain":
                        levels.extend(range(19, 23))
                    for hp in levels:
                        if hp <= spent:
                            raise ValueError("First play must leave a live enemy")
                        a = run_state(base, cards, relics, start, hp=hp)
                        b = run_state(base, cards, relics, after, hp=hp-spent, previous=a)
                        yield Case(arm, f"{foe}:{seed}:{hp}", "sequence",
                                   Decision(a, (i,)), Decision(b, (j,)))


def summarize(rows):
    groups = defaultdict(list)
    for key, plain in rows.items():
        if not key.startswith("plain."):
            continue
        foe, seed, hp_text = key.split(".", 1)[1].split(":")
        hp = int(hp_text)
        if hp <= 22:
            group, other_hp = "lethal", hp + 12
        else:
            group, other_hp = ("matched" if hp <= 34 else "open"), hp
        pair = (plain, rows[f"akabeko.{foe}:{seed}:{other_hp}"])
        groups[group].append(pair)
        if foe == "NIBBITS_WEAK":
            groups["original_" + group].append(pair)

    result = {}
    for group, pairs in groups.items():
        summary = dict(n=len(pairs))
        for i, arm in enumerate(DAMAGE):
            summary[arm] = {k: mean(pair[i][k] for pair in pairs)
                            for k in ("greedy_a", "greedy_b", "greedy_complete", "p_a", "p_b", "p_complete")}
        # Compute the intersection on matched observations, never from marginal rates.
        for key in ("greedy_a", "greedy_complete"):
            summary[key] = {category: sum((a[key], b[key]) == flags for a, b in pairs)
                            for category, flags in (("both", (1, 1)), ("plain_only", (1, 0)),
                                                    ("akabeko_only", (0, 1)), ("neither", (0, 0)))}
        result[group] = summary
    return result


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
        stage = snapshot(Path(path), cases)
        stage["results"] = summarize(stage["results"])
        stages[label] = stage
    report = dict(version=1, encounters=FOES, damage=DAMAGE, stages=stages)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
