"""Follow up the v2 Akabeko order contrast on a fixed 3 x 3 attack grid."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from combat import Combat
from .identities import visible_ids
from .mechanics import template
from .mechanics_benchmark import Case, Decision, snapshot

SETUPS = ("Bash", "Uppercut", "Thunderclap")
HITS = ("TwinStrike", "SwordBoomerang", "Conflagration")
ENCOUNTERS = ("FOGMOG_NORMAL", "MAWLER_NORMAL", "VINE_SHAMBLER_NORMAL", "FUZZY_WURM_CRAWLER_WEAK")


def grid(engine, base, cards):
    for setup in SETUPS:
        for hit in HITS:
            deck = [hit, setup]
            name = setup + "_" + hit
            for encounter in ENCOUNTERS:
                for seed in (1, 3):
                    pair = []
                    for relic, code in (("OldCoin", "OLD_COIN"), ("Akabeko", "AKABEKO")):
                        paths = {}
                        for first in deck:
                            start = engine.reset(seed, encounter, deck=deck, relics=["BurningBlood", relic])
                            i, = [i for i, a in enumerate(start["actions"]) if a["type"] == "play"
                                  and start["hand"][a["slot"]]["kind"] == first]
                            after = engine.step(i)
                            finish = engine.step(0)
                            hp = start["enemies"][0]["hp"]
                            damage = hp - finish["enemies"][0]["hp"]
                            if damage >= hp or after["actions"][0]["type"] != "play":
                                raise ValueError((name, encounter, first))
                            paths[first] = (damage, start, i, after)
                        active = relic == "Akabeko"
                        best = hit if active else setup
                        damage, start, i, after = paths[best]
                        worse = paths[setup if active else hit][0]
                        if not damage > worse:
                            raise ValueError((name, encounter, relic, damage, worse))
                        run = dict(base, combat=start, deck=[cards[k] for k in deck],
                                   relics=[base["relics"][0], dict(kind=relic, id=code)],
                                   relic_display=[base["relic_display"][0], [None, "Normal", False]])
                        pair.append(Decision(run, (paths[hit][2],)))
                        if active:
                            # Only the stronger line kills, and both plays are necessary.
                            lethal_hp = max(worse, hp - after["enemies"][0]["hp"]) + 1
                            if lethal_hp > damage:
                                raise ValueError("No two-step lethal window")
                            steps = []
                            for c, index in ((start, i), (after, 0)):
                                enemy = c["enemies"][0]
                                remaining = lethal_hp - (hp - enemy["hp"])
                                if remaining < 1:
                                    raise ValueError("First hit already lethal")
                                s = dict(run, combat=dict(c, enemies=[dict(enemy, hp=remaining)]))
                                if steps:
                                    s["_card_instances"] = visible_ids(run)[0]
                                steps.append(Decision(s, (index,)))
                            yield Case("lethal", name, "sequence", *steps)
                    yield Case("order", name, "switch", *pair)


def audit_panel():
    with Combat() as engine:
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True)
                 for c in engine.list_catalog()["ironclad_cards"]}
        return list(grid(engine, template(), cards))


def audit(path, cases):
    stage = snapshot(path, cases)
    rows = stage["results"]
    order = [v for v in rows.values() if v["group"] == "order"]
    stage["summary"] = dict(n=sum(r["n"] for r in order))
    for key in ("greedy_a", "greedy_b", "p_a", "p_b", "paired_pass"):
        stage["summary"][key] = mean(v[key] for v in order)
    for key in ("greedy_complete", "p_complete"):
        stage["summary"][key] = mean(v[key] for v in rows.values() if v["group"] == "lethal")
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", metavar="LABEL=PATH")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = audit_panel()
    stages = {}
    for spec in args.checkpoints:
        label, _, path = spec.partition("=")
        if not label or label in stages or not Path(path).is_file():
            parser.error(f"Expected unique LABEL=PATH, got {spec}")
        stages[label] = audit(Path(path), cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(version=1, encounters=ENCOUNTERS, stages=stages),
                                   allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
