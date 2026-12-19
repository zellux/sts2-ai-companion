"""Decision traces and paired contrasts for Mechanics Benchmark v3."""
import json
import math
from statistics import mean, quantiles

from .env import legal_actions


def nib_cases():
    from . import tactical
    from .mechanics_benchmark import Case, Decision

    originals = [c for c in tactical.fixtures() if c["id"] in ("C09", "C10")]
    for reverse in (False, True):
        cases = [dict(c, hand=c["hand"][::-1] if reverse else c["hand"]) for c in originals]
        cases.append(dict(cases[0], id="bare", pen_nib=None, task="max_damage",
                          goal="max_damage", damage=52))
        nodes = tactical.panel(cases)

        def decision(key, display=None):
            node = nodes[key]
            state = node["state"]
            if display:
                state = dict(state, relic_display=nodes[display]["state"]["relic_display"])
            return Decision(state, (node["labels"].index("Bludgeon"),))

        a, d = decision("C09"), decision("C10")
        yield Case("order", "PenNib_order", "switch", a, d)
        yield Case("order", "PenNib_display_only", "preference", a, decision("C09", "C10"))
        yield Case("order", "PenNib_preview_only", "preference", a, decision("C10", "C09"))
        yield Case("order", "PenNib_bare", "preference", decision("bare"), a)


def trace(decision, raw, probs):
    state = decision.state
    actions = []
    for i, (act, p) in enumerate(zip(legal_actions(state), probs, strict=True)):
        card = state["combat"]["hand"][act["slot"]] if act["type"] == "play" else act.get("card")
        actions.append(dict(index=i, action=act, card_kind=card.get("kind") if isinstance(card, dict) else None,
                            raw_logit=raw[i], probability=p))
    return dict(actions=actions, targets=decision.targets, greedy=probs.index(max(probs)),
                entropy=-sum(p * math.log(p) for p in probs if p),
                logit_span=max(raw[:len(probs)]) - min(raw[:len(probs)]))


def contrast(record, expected):
    actions = record["actions"]
    target = record["targets"]
    # Multiple legal targets for the same rival (Letter Opener) count together.
    rival = [a["index"] for a in actions if a["action"]["type"] == "play" and a["index"] not in target]
    if len({actions[i]["card_kind"] for i in rival}) != 1:
        raise ValueError("Expected one rival card for this contrast")
    other = [i for i in range(len(actions)) if i not in target and i not in rival]
    z = [a["raw_logit"] for a in actions]
    best = max(other, key=z.__getitem__, default=None)
    correct = target if expected else rival
    top = max(z[i] for i in correct)
    return dict(m=max(z[i] for i in target) - max(z[i] for i in rival),
                pair_mass=sum(a["probability"] for a in actions if a["index"] not in other),
                other_mass=sum(actions[i]["probability"] for i in other),
                best_other_index=best, best_other_action=None if best is None else actions[best]["action"], best_other_logit=None if best is None else z[best],
                target_rank=1 + sum(x > max(z[i] for i in target) for x in z),
                global_margin=None if expected is None else top - max(x for i, x in enumerate(z) if i not in correct),
                entropy=record["entropy"], logit_span=record["logit_span"])


def decompose(a, b):
    s, bias = (b-a)/2, (b+a)/2
    return dict(sensitivity=s, base_preference=bias, switch_margin=s-abs(bias))


class Audit:
    def __init__(self, stream, checkpoint):
        self.stream = stream
        self.checkpoint = checkpoint
        self.rows = []

    def add(self, case, logits, probs):
        key = f"{case.group}.{case.name}"
        pair = dict(id=len(self.rows), test=key, metric=case.metric)
        self.rows.append(pair)
        switch = case.metric in ("flip", "switch")
        compare = switch or case.metric == "control" or case.group == "order" or (
            case.group == "threshold" and case.name.startswith("PenNib"))
        for i, (side, decision) in enumerate(zip("ab", (case.a, case.b))):
            record = trace(decision, logits[i], probs[i])
            if compare:
                expected = bool(i and switch) if switch or case.metric == "control" else None
                pair[side] = contrast(record, expected)
            if key in ("order.PenNib_order", "threshold.Akabeko_order"):
                pair[side]["choices"] = [[a["card_kind"] or a["action"]["type"], a["raw_logit"],
                                           a["probability"]] for a in record["actions"]]
            record.update(checkpoint=self.checkpoint, pair_id=pair["id"], test=key, side=side,
                          state=decision.state)
            self.stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        if compare:
            a, b = pair["a"], pair["b"]
            pair.update(decompose(a["m"], b["m"]))
            if switch:
                pair.update(pairwise_pass=pair["switch_margin"] > 0,
                            global_pass=min(a["global_margin"], b["global_margin"]) > 0)
            else:
                del pair["switch_margin"]

    def summarize(self, results):
        for key, result in results.items():
            rows = [r for r in self.rows if r["test"] == key and "a" in r]
            if not rows:
                continue
            if key in ("order.PenNib_order", "threshold.PenNib_bonus"):
                group = key.split(".")[0]
                def arm(suffix):
                    return [r for r in self.rows if r["test"] == f"{group}.PenNib_{suffix}"]
                for row, display, preview in zip(rows, arm("display_only"), arm("preview_only"), strict=True):
                    a, d = row["a"]["m"], row["b"]["m"]
                    b, c = display["b"]["m"], preview["b"]["m"]
                    row.update(display_effect=b-a, preview_effect=c-a, interaction=d-b-c+a)
            for field in ("sensitivity", "base_preference", "switch_margin", "pairwise_pass",
                          "global_pass", "display_effect", "preview_effect", "interaction"):
                if field in rows[0]:
                    values = [r[field] for r in rows]
                    result[field] = mean(values)
                    if not field.endswith("pass") and len(values) > 1:
                        result[field + "_p10_p50_p90"] = quantiles(values, n=10, method="inclusive")[::4]
            for field in ("pair_mass", "other_mass", "entropy", "logit_span"):
                result[field] = mean(r[s][field] for r in rows for s in "ab")
