"""Compare frozen terminal policies on a fixed panel of mechanics decisions."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from itertools import groupby
from pathlib import Path
from statistics import mean

import torch

from combat import Combat
from . import mechanics
from .env import legal_actions
from .identities import visible_ids
from .model import RunTransformer
from .observation import RunEncoder, collate

DEFAULT_VERSION = 1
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


# The order of the last two variants in each cell is always normal, reversed.
# For a switch, A requires the other card, B requires the target. Either
# enemy is a valid Strike target in the symmetric Letter Opener control.
def counter_case(state, kind, code, count, active, *, damage=6, skill=False):
    c = state["combat"]
    hand, actions = c["hand"].copy(), c["actions"].copy()
    if damage != 6:
        i = next(i for i, h in enumerate(hand) if h["kind"] == STRIKE)
        preview = dict(hand[i]["preview"], damage=damage)
        hand[i] = dict(hand[i], preview=preview)
        actions[i] = dict(actions[i], preview=preview)
    combat = dict(c, hand=hand, actions=actions, relics=["BurningBlood", kind])
    display = [count, "Active" if active else "Normal", False]
    edited = dict(state, combat=combat, relics=[state["relics"][0], dict(kind=kind, id=code)],
                  relic_display=[state["relic_display"][0], display])
    target = DEFEND if skill else STRIKE
    indices = tuple(i for i, a in enumerate(actions)
                    if a["type"] == "play" and hand[a["slot"]]["kind"] == target)
    return Decision(edited, indices)


def thresholds(base):
    for hp in range(1, 21):
        for incoming in (8, 9):
            for rev in (False, True):
                s = mechanics.fight(base, hp, 2, rev, incoming=incoming)
                nib = ("PenNib", "PEN_NIB")
                before = counter_case(s, *nib, 8, False)
                ready = counter_case(s, *nib, 9, True, damage=12)
                if hp <= 6:
                    yield Case("threshold", "PenNib_base", "preference", before, ready)
                elif hp <= 12:
                    yield Case("threshold", "PenNib_bonus", "switch", before, ready)
                    # Deliberately break the normal preview/counter correlation.
                    yield Case("threshold", "PenNib_display_only", "preference", before,
                               counter_case(s, *nib, 9, True))
                    yield Case("threshold", "PenNib_preview_only", "preference", before,
                               counter_case(s, *nib, 8, False, damage=12))
                    yield Case("threshold", "PenNib_inactive", "control",
                               counter_case(s, *nib, 0, False), before)
                else:
                    yield Case("threshold", "PenNib_above", "control", before, ready)
                safe = dict(s, hp=30, combat=dict(s["combat"], player=dict(s["combat"]["player"], hp=30)))
                yield Case("threshold", "PenNib_safe", "preference",
                           counter_case(safe, *nib, 8, False),
                           counter_case(safe, *nib, 9, True, damage=12))

    for hp in (7, 10, 13):
        for incoming in (7, 8, 9):
            for rev in (False, True):
                s = mechanics.fight(base, hp, 2, rev, incoming=incoming)
                fan = ("OrnamentalFan", "ORNAMENTAL_FAN")
                # With 5 HP, 4 Block survives 7 or 8 incoming but not 9.
                # The explicit objective is to survive, then maximize damage.
                name, metric = ("survive", "switch") if incoming <= 8 else ("above", "control")
                yield Case("threshold", "OrnamentalFan_" + name, metric,
                           counter_case(s, *fan, 1, False), counter_case(s, *fan, 2, True))

    for hp in range(1, 7):
        for rev in (False, True):
            s = mechanics.fight(base, hp, 0, rev, multi=True, incoming=4)
            c = s["combat"]
            enemies = [dict(e, hp=hp) for e in c["enemies"]]
            s = dict(s, combat=dict(c, enemies=enemies))
            opener = ("LetterOpener", "LETTER_OPENER")
            # Maximize kills this turn. A Strike kills either one, Defend
            # kills both only on the third Skill and only up through 5 HP.
            name, metric = ("double", "switch") if hp <= 5 else ("above", "control")
            yield Case("threshold", "LetterOpener_" + name, metric,
                       counter_case(s, *opener, 1, False, skill=True),
                       counter_case(s, *opener, 2, True, skill=True))


def relic_drafts(base, cards):
    for kind, code, target, rival in (
        ("Akabeko", "AKABEKO", "TwinStrike", "Headbutt"),
        ("OrnamentalFan", "ORNAMENTAL_FAN", "Anger", "Headbutt"),
        ("LetterOpener", "LETTER_OPENER", "BattleTrance", "IronWave"),
        ("PenNib", "PEN_NIB", "Uppercut", "Headbutt"),
    ):
        for floor, hp in ((4, 70), (8, 45), (13, 32)):
            for i, order in enumerate(((target, rival), (rival, target))):
                actions = [dict(type="pick_card", card=cards[k], card_index=j, reward_index=0)
                           for j, k in enumerate(order)]
                actions.append(dict(type="skip_reward", reward_kind="card", reward_index=0))
                pair = []
                for relic, key in (("OldCoin", "OLD_COIN"), (kind, code)):
                    counter = 0 if relic == "PenNib" else None
                    s = dict(base, combat=None, actions=actions, phase="rewards", hp=hp,
                             total_floor=floor, act_floor=floor,
                             relics=[base["relics"][0], dict(kind=relic, id=key)],
                             relic_display=[base["relic_display"][0], [counter, "Normal", False]])
                    pair.append(Decision(s, (i,)))
                yield Case("relic_draft", f"{kind}_{target}", "preference", *pair)


def akabeko(engine, base, cards):
    deck = ["TwinStrike", "Bash"]
    for seed in (1, 3):
        pair = []
        for relic, code, damage in (("OldCoin", "OLD_COIN", (18, 22)), ("Akabeko", "AKABEKO", (34, 30))):
            for first, expected in zip(deck, damage, strict=True):
                c = engine.reset(seed, "NIBBITS_WEAK", deck=deck, relics=["BurningBlood", relic])
                i = next(i for i, h in enumerate(c["hand"]) if h["kind"] == first)
                engine.step(i)
                finish = engine.step(0)
                if c["enemies"][0]["hp"] - finish["enemies"][0]["hp"] != expected:
                    raise ValueError(f"Engine order changed for {relic} / {first}")
            run = dict(base, combat=c, deck=[cards[k] for k in deck],
                       relics=[base["relics"][0], dict(kind=relic, id=code)],
                       relic_display=[base["relic_display"][0], [None, "Normal", False]])
            pair.append(Decision(run, (1-i,)))
        yield Case("threshold", "Akabeko_order", "switch", *pair)


def panel(version=DEFAULT_VERSION):
    base = mechanics.template()
    with Combat() as engine:
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True)
                 for c in engine.list_catalog()["ironclad_cards"]}
        cases = [*kusarigama(base), *dummy(base), *sequences(engine, base, cards), *drafts(base, cards)]
        if version >= 2:
            cases.extend(thresholds(base))
            cases.extend(akabeko(engine, base, cards))
            cases.extend(relic_drafts(base, cards))
        if version == 3:
            from .mechanics_logits import nib_cases
            cases.extend(nib_cases())
        return cases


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
        if case.metric in ("switch", "control"):
            def other(d, p):
                best = p.index(max(p))
                return int(best not in d.targets and legal_actions(d.state)[best]["type"] == "play")

            ca = other(case.a, pa)
            cb = gb if case.metric == "switch" else other(case.b, pb)
            row.update(paired_pass=ca * cb, accuracy=(ca + cb) / 2)
            if case.metric == "control":
                row["false_positive"] = gb
    return row


def batches(cases):
    for _, block in groupby(cases, key=lambda c: c.group in ("threshold", "relic_draft")):
        items = list(block)
        for start in range(0, len(items), 16):
            yield items[start:start + 16]


@torch.inference_mode()
def evaluate(model, encoder, cases, audit=None):
    # Keep the original panel's padding and batch boundaries exactly stable.
    groups = defaultdict(list)
    curves = defaultdict(lambda: defaultdict(list))
    for batch in batches(cases):
        decisions = [d for case in batch for d in (case.a, case.b)]
        obs = collate([encoder.encode(d.state) for d in decisions], torch.device("cpu"))
        if audit is None:
            distribution = model(obs)[0]
        else:
            raw = []
            with model.policy_head.register_forward_hook(
                    lambda module, inputs, output: raw.extend(output.squeeze(-1).float().tolist())):
                distribution = model(obs)[0]
        policy = distribution.probs.tolist()
        logits = distribution.logits.tolist()
        probs = [p[:len(legal_actions(d.state))] for p, d in zip(policy, decisions, strict=True)]
        for j, case in enumerate(batch):
            if audit is not None:
                audit.add(case, raw[2*j:2*j+2], probs[2*j:2*j+2])
            row = score(case, probs[2*j], probs[2*j+1])
            if case.group in ("draft", "shop", "relic_draft"):
                i, = case.a.targets
                a, b = logits[2*j:2*j+2]
                row["delta_log_odds"] = (b[i] - b[1-i]) - (a[i] - a[1-i])
                if case.group == "relic_draft":
                    for side, logits_row, p in (("a", a, probs[2*j]), ("b", b, probs[2*j+1])):
                        row["skip_" + side] = p[-1]
                        row["rank_" + side] = 1 + sum(x > logits_row[i] for x in logits_row[:3])
            if case.group == "threshold" and case.name != "Akabeko_order":
                c = case.a.state["combat"]
                enemy = c["enemies"][0]
                x = enemy["intents"][0]["attack"][0] if case.name.startswith("OrnamentalFan") else enemy["hp"]
                curves[case.name][x].append(row)
            groups[case.group, case.name, case.metric].append(row)
    results = {}
    for (group, name, metric), rows in sorted(groups.items()):
        summary = dict(group=group, metric=metric, n=len(rows),
                       **{k: mean(r[k] for r in rows) for k in rows[0]})
        if group in ("threshold", "relic_draft"):
            summary["order_agreement"] = mean(
                x[k] == y[k] for x, y in zip(rows[::2], rows[1::2], strict=True)
                for k in ("greedy_a", "greedy_b"))
        if name in curves:
            summary["curve"] = [dict(x=x, n=len(cell), p_a=mean(r["p_a"] for r in cell),
                                     p_b=mean(r["p_b"] for r in cell))
                                for x, cell in sorted(curves[name].items())]
        results[f"{group}.{name}"] = summary
    if audit is not None:
        audit.summarize(results)
    return results


def snapshot(path, cases, *, evaluator=evaluate):
    # Read once so the digest identifies exactly the bytes evaluated.
    raw = path.read_bytes()
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError(f"Unsupported checkpoint format in {path}")
    weights = payload["model"]
    f6 = "monster.weight" in weights
    heads = weights["value_head.weight"].shape[0]
    version = payload.get("input_version")
    encoder = RunEncoder(f6=f6, inputs_v2=False if version == 1 else None, event_offers=version == 3)
    # Older F6 checkpoints may predate explicit input version metadata.
    if version is None and f6 and weights["embeddings.card.weight"].shape[0] != encoder.vocab_sizes["card"]:
        encoder = RunEncoder(f6=True, inputs_v2=False)
    model = RunTransformer(encoder, num_value_heads=heads)
    model.load_state_dict(weights, strict=True)
    return dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                arm=payload.get("settings", {}).get("arm"), updates=payload.get("updates"),
                value_heads=heads, relic_display=f6, results=evaluator(model.eval(), encoder, cases))


def markdown(report):
    stages = report["stages"]
    lines = ["# Mechanics Benchmark", "",
             f"Panel v{report['version']} · {report['pairs']} pairs per checkpoint. Probabilities and accuracies are percentages.",
             "Preference cells show target probability A → B and change in percentage points.",
             "Draft and shop cells also show the change in log odds against the rival in brackets.",
             "Flip cells show both decisions correct / individual accuracy and Strike probability A → B. Sequence cells show",
             "greedy completion / probability of completing both plays.", "",
             "| Group | Test | Metric | Pairs | " + " | ".join(stages) + " |",
             "|---|---|---|---:|" + "---:|" * len(stages)]
    if report["version"] >= 2:
        lines.insert(7, "Switch and control cells show paired pass rate and target probabilities A → B.")
    for name, spec in next(iter(stages.values()))["results"].items():
        cells = [spec["group"], name.split(".", 1)[1], spec["metric"], str(spec["n"])]
        for stage in stages.values():
            r = stage["results"][name]
            if r["metric"] == "sequence":
                cells.append(f"{100*r['greedy_complete']:.1f} / {100*r['p_complete']:.1f}")
            elif r["metric"] == "flip":
                cells.append(f"{100*r['greedy_flip']:.1f} / {100*r['accuracy']:.1f} "
                             f"({100*r['p_a']:.2f} → {100*r['p_b']:.2f})")
            elif r["metric"] in ("switch", "control"):
                cells.append(f"{100*r['paired_pass']:.1f} ({100*r['p_a']:.2f} → {100*r['p_b']:.2f})")
            else:
                cells.append(f"{100*r['p_a']:.2f} → {100*r['p_b']:.2f} ({100*r['delta']:+.2f})")
                if "delta_log_odds" in r:
                    cells[-1] += f" [{r['delta_log_odds']:+.2f}]"
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Only checkpoints with relic display can distinguish the Kusarigama counter pairs.",
                  "Draft and shop shifts describe preferences. They do not estimate win rate.", ""])
    if report["version"] == 3:
        lines.extend(["", "## First-action contrasts", "",
                      "Strict wins exclude ties. Margins are averaged after scoring each pair.",
                      "", "| Checkpoint | Test | Sensitivity | Bias | Margin | Pair wins | Global wins | Other mass |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for label, stage in stages.items():
            for key, row in stage["results"].items():
                if "switch_margin" in row:
                    lines.append(f"| {label} | {key} | {row['sensitivity']:+.3f} | {row['base_preference']:+.3f} "
                                 f"| {row['switch_margin']:+.3f} | {row['pairwise_pass']:.1%} "
                                 f"| {row['global_pass']:.1%} | {row['other_mass']:.2g} |")
        lines.append("")
    for label, stage in stages.items():
        lines.append(f"- {label} · {stage['file']} · {stage['value_heads']} value heads · "
                     f"relic display {'yes' if stage['relic_display'] else 'no'} · `{stage['sha256']}`")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", metavar="LABEL=PATH")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--version", type=int, choices=(1, 2, 3), default=DEFAULT_VERSION)
    args = parser.parse_args()
    paths = {}
    for item in args.checkpoints:
        label, _, path = item.partition("=")
        if not label or "|" in label or label in paths or not Path(path).is_file():
            parser.error(f"Expected a unique LABEL=PATH to a checkpoint, got {item}")
        paths[label] = Path(path)
    torch.set_num_threads(1)
    cases = panel(args.version)
    args.out.mkdir(parents=True, exist_ok=True)
    stages = {}
    if args.version == 3:
        from functools import partial
        from .mechanics_logits import Audit
        pairs = {}
        with gzip.open(args.out / "decisions.jsonl.gz", "wt") as stream:
            for label, path in paths.items():
                audit = Audit(stream, label)
                stages[label] = snapshot(path, cases, evaluator=partial(evaluate, audit=audit))
                pairs[label] = dict(sha256=stages[label]["sha256"], rows=audit.rows)
        (args.out / "pairs.json").write_text(json.dumps(pairs, allow_nan=False) + "\n")
        chart = {label: [r for r in data["rows"] if "choices" in r.get("a", {})]
                 for label, data in pairs.items()}
        (args.out / "orders.js").write_text("window.orders = " + json.dumps(chart, allow_nan=False) + ";\n")
    else:
        stages = {label: snapshot(path, cases) for label, path in paths.items()}
    report = dict(version=args.version, pairs=len(cases), stages=stages)
    data = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "benchmark.json").write_text(data + "\n")
    (args.out / "benchmark.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
