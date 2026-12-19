"""Compare frozen terminal policies on a fixed panel of mechanics decisions."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

import torch

from combat import Combat
from . import mechanics
from .env import legal_actions
from .identities import visible_ids
from .model import RunTransformer
from .observation import RunEncoder, collate

VERSION = 1
STRIKE = "StrikeIronclad"
DEFEND = "DefendIronclad"


@dataclass(frozen=True)
class Decision:
    state: dict
    targets: tuple[int, ...]


@dataclass(frozen=True)
class Case:
    group: str
    name: str
    # A flip requires Defend in A and Strike in B.
    # A sequence requires both choices. Preferences have no correctness label.
    metric: str
    a: Decision
    b: Decision


def kusarigama(base):
    """Pair the original probe's variants in generation order."""
    groups = defaultdict(list)
    for (name, hp, count), state, index in mechanics.cases(base):
        targets = (0, 2) if name == "combo" else (index,)
        groups[name, hp, count].append(Decision(state, targets))
    for (name, hp, count), rows in groups.items():
        if count:
            continue
        end = 1 if name in ("combo", "shop") else 2
        for a, b in zip(rows, groups[name, hp, end], strict=True):
            if name in ("single", "safe"):
                region = "base" if hp <= 6 else "bonus" if hp <= 12 else "above"
                label = f"kusarigama_{name}_{region}"
                if name == "single":
                    yield Case("relic", label, "flip" if region == "bonus" else "preference", a, b)
                    if hp == 7:
                        # Match order and incoming damage at the ordinary lethal boundary.
                        enemy = dict(a.state["combat"]["enemies"][0], hp=6)
                        combat = dict(a.state["combat"], enemies=[enemy])
                        yield Case("combat", "strike_lethal", "flip", a,
                                   Decision(dict(a.state, combat=combat), a.targets))
                else:
                    yield Case("relic", label, "preference", a, b)
            else:
                group = "shop" if name == "shop" else "combat"
                yield Case(group, f"kusarigama_{name}", "preference", a, b)


def dummy(base):
    # Unlike Kusarigama, Strike Dummy is already reflected in the preview.
    for reverse in (False, True):
        for incoming in (8, 9):
            for hp in (7, 8, 9):
                s = mechanics.fight(base, hp, 0, reverse, incoming=incoming)
                c = s["combat"]
                pair = []
                i = int(reverse)
                for kind, key, damage in (("OldCoin", "OLD_COIN", 6), ("StrikeDummy", "STRIKE_DUMMY", 9)):
                    hand, actions = c["hand"].copy(), c["actions"].copy()
                    preview = dict(hand[i]["preview"], damage=damage)
                    hand[i] = dict(hand[i], preview=preview)
                    actions[i] = dict(actions[i], preview=preview)
                    combat = dict(c, hand=hand, actions=actions, relics=["BurningBlood", kind])
                    state = dict(s, combat=combat, relics=[s["relics"][0], dict(kind=kind, id=key)],
                                 relic_display=[[None, "Normal", False]] * 2)
                    pair.append(Decision(state, (i,)))
                yield Case("relic", "strike_dummy", "flip", *pair)


# Setup card, payoff, energy, reverse damage, ordered damage.
COMBOS = (
    ("Bash", STRIKE, 3, 14, 17),
    ("Inflame", "TwinStrike", 2, 10, 14),
    (DEFEND, "BodySlam", 2, 0, 5),
)


def sequences(engine, base, cards):
    for setup, payoff, energy, low, high in COMBOS:
        deck = [setup, payoff]
        for seed in (1, 3):
            for first, damage in ((payoff, low), (setup, high)):
                start = engine.reset(seed, "NIBBITS_WEAK", deck=deck, max_energy=energy, hp=5)
                i = next(j for j, a in enumerate(start["actions"])
                         if a["type"] == "play" and start["hand"][a["slot"]]["kind"] == first)
                after = engine.step(i)
                finish = engine.step(0)
                initial_hp = start["enemies"][0]["hp"]
                if (after["actions"][0]["type"] != "play"
                        or initial_hp - finish["enemies"][0]["hp"] != damage):
                    raise ValueError(f"Engine damage changed for {first} first in {deck}")
            # The final replay above is the setup-first path. Only edit visible HP.
            run = dict(base, hp=5, deck=[cards[k] for k in deck], potions=[], potions_held=0,
                       relics=base["relics"][:1], relic_display=base["relic_display"][:1])
            for hp in range(low + 1, high + 1):
                steps = []
                for combat, index in ((start, i), (after, 0)):
                    enemy = combat["enemies"][0]
                    remaining = hp - (initial_hp - enemy["hp"])
                    state = dict(run, combat=dict(combat, enemies=[dict(enemy, hp=remaining)]))
                    if steps:
                        state["_card_instances"] = visible_ids(steps[0].state)[0]
                    steps.append(Decision(state, (index,)))
                yield Case("synergy", f"{setup}_{payoff}", "sequence", *steps)


# Candidate, competing offer, control deck addition, synergy deck addition.
DRAFT = (
    ("TwinStrike", "Headbutt", "FeelNoPain", "Inflame"),
    ("BodySlam", "Headbutt", "BurningPact", "ShrugItOff"),
    ("FeelNoPain", "Inflame", "ShrugItOff", "BurningPact"),
    ("Rupture", "Inflame", "BattleTrance", "Bloodletting"),
)


def drafts(base, cards):
    for target, rival, control, support in DRAFT:
        for floor, hp in ((4, 70), (8, 45), (13, 32)):
            for index, order in enumerate(((target, rival), (rival, target))):
                actions = [dict(type="pick_card", card=cards[k], card_index=i, reward_index=0)
                           for i, k in enumerate(order)]
                actions.append(dict(type="skip_reward", reward_kind="card", reward_index=0))
                run = dict(base, phase="rewards", combat=None, actions=actions, hp=hp,
                           act_floor=floor, total_floor=floor, relics=base["relics"][:1],
                           relic_display=base["relic_display"][:1])
                pair = [Decision(dict(run, deck=base["deck"] + [cards[k]]), (index,))
                        for k in (control, support)]
                yield Case("draft", f"{support}_{target}", "preference", *pair)

                if target == "TwinStrike":
                    relic_pair = []
                    for kind, key in (("OldCoin", "OLD_COIN"), ("StrikeDummy", "STRIKE_DUMMY")):
                        state = dict(run, relics=run["relics"] + [dict(kind=kind, id=key)],
                                     relic_display=run["relic_display"] + [[None, "Normal", False]])
                        relic_pair.append(Decision(state, (index,)))
                    yield Case("draft", "StrikeDummy_TwinStrike", "preference", *relic_pair)


def panel():
    base = mechanics.template()
    with Combat() as engine:
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True)
                 for c in engine.list_catalog()["ironclad_cards"]}
        return [*kusarigama(base), *dummy(base), *sequences(engine, base, cards), *drafts(base, cards)]


def score(case, pa, pb):
    def target(d, probs):
        return sum(probs[i] for i in d.targets), int(probs.index(max(probs)) in d.targets)

    a, ga = target(case.a, pa)
    b, gb = target(case.b, pb)
    row = dict(p_a=a, p_b=b, greedy_a=ga, greedy_b=gb)
    if case.metric == "sequence":
        row.update(p_complete=a * b, greedy_complete=ga * gb)
    else:
        row.update(delta=b - a)
        if case.metric == "flip":
            # Ending the turn is also a miss, even though it rejects Strike.
            defend = 1 - case.a.targets[0]
            correct = int(pa.index(max(pa)) == defend)
            row.update(greedy_flip=correct * gb, accuracy=(correct + gb) / 2,
                       correct_mass=(pa[defend] + b) / 2)
    return row


@torch.inference_mode()
def evaluate(model, encoder, cases):
    groups = defaultdict(list)
    for start in range(0, len(cases), 16):
        batch = cases[start:start + 16]
        decisions = [d for case in batch for d in (case.a, case.b)]
        obs = collate([encoder.encode(d.state) for d in decisions], torch.device("cpu"))
        distribution = model(obs)[0]
        policy = distribution.probs.tolist()
        logits = distribution.logits.tolist()
        probs = [p[:len(legal_actions(d.state))] for p, d in zip(policy, decisions, strict=True)]
        for j, case in enumerate(batch):
            row = score(case, probs[2*j], probs[2*j+1])
            if case.group in ("draft", "shop"):
                i, = case.a.targets
                a, b = logits[2*j:2*j+2]
                row["delta_log_odds"] = (b[i] - b[1-i]) - (a[i] - a[1-i])
            groups[case.group, case.name, case.metric].append(row)
    return {f"{group}.{name}": dict(group=group, metric=metric, n=len(rows),
                       **{k: mean(r[k] for r in rows) for k in rows[0]})
            for (group, name, metric), rows in sorted(groups.items())}


def snapshot(path, cases):
    # Read once so the digest identifies exactly the bytes evaluated.
    raw = path.read_bytes()
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError(f"Unsupported checkpoint format in {path}")
    weights = payload["model"]
    f6 = "monster.weight" in weights
    heads = weights["value_head.weight"].shape[0]
    encoder = RunEncoder(f6=f6)
    model = RunTransformer(encoder, num_value_heads=heads)
    model.load_state_dict(weights, strict=True)
    return dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                arm=payload.get("settings", {}).get("arm"), updates=payload.get("updates"),
                value_heads=heads, relic_display=f6, results=evaluate(model.eval(), encoder, cases))


def markdown(report):
    stages = report["stages"]
    lines = ["# Mechanics Benchmark", "",
             f"Panel v{VERSION} · {report['pairs']} pairs per checkpoint. Probabilities and accuracies are percentages.",
             "Preference cells show target probability A → B and change in percentage points.",
             "Draft and shop cells also show the change in log odds against the rival in brackets.",
             "Flip cells show both decisions correct / individual accuracy and Strike probability A → B. Sequence cells show",
             "greedy completion / probability of completing both plays.", "",
             "| Group | Test | Metric | Pairs | " + " | ".join(stages) + " |",
             "|---|---|---|---:|" + "---:|" * len(stages)]
    for name, spec in next(iter(stages.values()))["results"].items():
        cells = [spec["group"], name.split(".", 1)[1], spec["metric"], str(spec["n"])]
        for stage in stages.values():
            r = stage["results"][name]
            if r["metric"] == "sequence":
                cells.append(f"{100*r['greedy_complete']:.1f} / {100*r['p_complete']:.1f}")
            elif r["metric"] == "flip":
                cells.append(f"{100*r['greedy_flip']:.1f} / {100*r['accuracy']:.1f} "
                             f"({100*r['p_a']:.2f} → {100*r['p_b']:.2f})")
            else:
                cells.append(f"{100*r['p_a']:.2f} → {100*r['p_b']:.2f} ({100*r['delta']:+.2f})")
                if "delta_log_odds" in r:
                    cells[-1] += f" [{r['delta_log_odds']:+.2f}]"
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Only checkpoints with relic display can distinguish the Kusarigama counter pairs.",
                  "Draft and shop shifts describe preferences. They do not estimate win rate.", ""])
    for label, stage in stages.items():
        lines.append(f"- {label} · {stage['file']} · {stage['value_heads']} value heads · "
                     f"relic display {'yes' if stage['relic_display'] else 'no'} · `{stage['sha256']}`")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", metavar="LABEL=PATH")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    args = parser.parse_args()
    paths = {}
    for item in args.checkpoints:
        label, _, path = item.partition("=")
        if not label or "|" in label or label in paths or not Path(path).is_file():
            parser.error(f"Expected a unique LABEL=PATH to a checkpoint, got {item}")
        paths[label] = Path(path)
    torch.set_num_threads(1)
    cases = panel()
    report = dict(version=VERSION, pairs=len(cases),
                  stages={label: snapshot(path, cases) for label, path in paths.items()})
    data = json.dumps(report, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(data + "\n")
    (args.out / "benchmark.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
