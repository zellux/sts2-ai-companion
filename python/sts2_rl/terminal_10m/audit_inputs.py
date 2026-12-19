"""Count affected decisions once per category from bridge JSONL on stdin."""
from collections import Counter
from functools import lru_cache
import json
import sys

from .identities import MONSTER_INDEX
from .input_catalog import PATH
from .observation import RunEncoder


@lru_cache(maxsize=1)
def tables():
    encoder = RunEncoder()
    macro = encoder.macro
    vocab = encoder.combat.protocol.raw["vocab"]
    extra = json.loads(PATH.read_text())
    return macro, {k: frozenset(v) for k, v in vocab.items()}, extra


def audit(states, *, live=False):
    macro, vocab, extra = tables()
    counts, gaps, unknown = Counter(), Counter(), Counter()
    remaining = Counter()
    covered = {k: set(extra[k]) for k in ("cards", "powers", "potions")}
    covered.update(target_types={"Self", "Myself", "AnyPlayer"}, keywords={"Eternal"}, action={"swap_potion"})
    for state in states:
        seen = set()

        def check(group, value, allowed=None):
            if value in (None, "", "__UNKNOWN__", "__PAD__", "__NONE__") or value not in (vocab[group] if allowed is None else allowed):
                seen.add((group, value))

        counts["states"] += 1
        b = state.get("combat") or {}
        actions = (b or state)["actions"]
        check("phase", state["phase"], [*macro.phase_to_idx, "combat"])
        check("boss", state.get("boss_id"), macro.boss_to_idx)
        if not live and len(state["relic_display"]) != len((b or state)["relics"]):
            seen.add(("missing", "relic_display"))
        for _, status, _ in state.get("relic_display", []):
            check("relic_status", status, ("Normal", "Active", "Disabled"))
        for r in state["relics"]:
            check("relics", r.get("kind"))
        for p in (b or state)["potions"]:
            check("potions", p.get("kind"))
        cards = list(state["deck"])
        if b:
            counts["combat"] += 1
            for kind in b["relics"]:
                check("relics", kind)
            for card in b["hand"]:
                if not {"target_type", "keywords", "cost", "preview", "card_type", "id"} <= card.keys():
                    seen.add(("missing", "hand_metadata"))
            check("room", b.get("room"), ("Monster", "Elite", "Boss"))
            if b.get("decision"):
                check("prompt_texts", b["decision"].get("prompt_text"))
            for pile in ("draw_pile", "discard_pile", "exhaust_pile"):
                for kind in b[pile]:
                    check("cards", kind)
            for unit in [b["player"], *b["enemies"]]:
                for power, _ in unit["powers"]:
                    check("powers", power)
            for enemy in b["enemies"]:
                if not live or "monster_id" in enemy:
                    check("monster", enemy.get("monster_id"), MONSTER_INDEX)
                for intent in enemy["intents"]:
                    check("intents", intent.get("kind"))
            cards.extend(b["hand"])
            counts["self_hand"] += any(c.get("target_type") == "Myself" for c in b["hand"])
            counts["self_play"] += any(a["type"] == "play" and
                                       b["hand"][a["slot"]].get("target_type") == "Myself" for a in actions)
        special = {a["reward_index"] for a in actions if a["type"] == "claim_reward"
                   and a.get("reward_kind") == "special_card" and "reward_index" in a}
        unmatched = False
        for a in actions:
            t = a["type"]
            check("action", t, ("end", "play", "potion", "choose_pick", "choose_done") if b else macro.act_type_to_idx)
            if t in ("pick_card", "choose_pick", "buy_card", "select_card") and not a.get("card"):
                seen.add(("missing_card", t))
            if t == "choose_pick" and not a.get("card", {}).get("target_type"):
                seen.add(("missing", "choice_target"))
            if t == "select_bundle" and not a.get("cards"):
                seen.add(("missing", "bundle"))
            if t == "swap_potion":
                check("potions", a.get("discard_kind"))
                check("potions", a.get("kind"))
            if a.get("card"):
                cards.append(a["card"])
            cards.extend(a.get("cards", []))
            if t == "event_option":
                check("event", a.get("event_id"), extra["events"])
            if t == "choose_node":
                check("point", a.get("point_type"), macro.point_type_to_idx)
            if t == "rest_option":
                check("rest", a.get("kind"), macro.rest_kind_to_idx)
            if t == "select_card":
                check("purpose", a.get("purpose"), macro.purpose_to_idx)
            if t in ("claim_reward", "skip_reward"):
                check("reward", a.get("reward_kind"), macro.reward_kind_to_idx)
                if a.get("reward_kind") == "other" and not (
                        t == "skip_reward" and a.get("reward_index") in special):
                    unmatched = True
            if t in ("take_relic", "ancient_option"):
                check("relics", a.get("relic_kind"))
            if t == "buy_relic" or (t == "claim_reward" and a.get("reward_kind") in ("relic", "wax_relic")):
                check("relics", a.get("kind"))
            if t == "potion":
                check("potions", a.get("potion_kind"))
            if t in ("buy_potion", "use_potion") or a.get("reward_kind") == "potion":
                check("potions", a.get("potion_kind", a.get("kind")))
        for card in cards:
            check("cards", card.get("kind"))
            check("card_types", card.get("card_type"))
            if "target_type" in card or "preview" in card or "gains_block" in card:
                check("target_types", card.get("target_type"))
            for kw in card.get("keywords", []):
                check("keywords", kw)
        gaps.update({key for key, _ in seen})
        unknown.update(f"{k}.{v}" for k, v in seen)
        for group, value in seen:
            if group == "reward" and value == "other" and not unmatched:
                continue
            if value not in covered.get(group, ()):
                remaining[f"{group}.{value}"] += 1
    return dict(counts=counts, legacy_gaps=gaps, by_name=unknown, unresolved=remaining)


if __name__ == "__main__":
    print(json.dumps(audit(map(json.loads, sys.stdin)), indent=2, sort_keys=True))
