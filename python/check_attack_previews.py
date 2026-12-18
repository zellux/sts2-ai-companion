"""Compare F5 combat action features against single-enemy simulator transitions."""
from collections import Counter
import hashlib
import json

from combat import Combat, ENGINE
from sts2_rl.terminal_10m.observation import RunEncoder


POTIONS = ["StrengthPotion", "VulnerablePotion"]
CONTEXTS = {
    "base": [], "strength": POTIONS[:1], "vulnerable": POTIONS[1:], "both": POTIONS,
    "lost_hp": ["Bloodletting"], "block": ["DefendIronclad"], "exhaust": ["SecondWind"],
}


def play_index(state, card_id):
    return next(i for i, a in enumerate(state["actions"])
                if a["type"] == "play" and a["card_id"] == card_id)


def measure(env, encoder, state, index):
    enemy, = state["enemies"]
    action = state["actions"][index]
    preview = action["preview"]
    # F5 uses the Stage 2 action vector as the prefix of each combat action.
    # Column 23 is HP damage after block and 24 is the single-target lethal flag.
    row = encoder.encode(state, validate=False)["action_feats"][index]
    predicted = round(row[23] * encoder.protocol.norm["damage_scale"])
    after = env.step(index)
    if after["status"] not in ("play", "won"):
        raise ValueError(f"Unresolved action: {after['status']}")
    remaining = 0 if after["status"] == "won" else after["enemies"][0]["hp"]
    return dict(target=action["target"], damage=preview["damage"], repeat=preview["repeat"], predicted=predicted,
                actual=enemy["hp"] - remaining, lethal=bool(row[24]), won=after["status"] == "won")


def probe(env, encoder, card, context):
    setup = CONTEXTS[context]
    filler = ["StrikeIronclad", "DefendIronclad", "Anger", "Bash"]
    if context == "exhaust":
        filler = ["SecondWind"] + ["DefendIronclad"] * 3
    elif context in ("lost_hp", "block"):
        filler[1] = setup[0]
    state = env.reset(1, "CEREMONIAL_BEAST_BOSS", deck=[card] + filler,
                      max_energy=4, no_relic=True, potions=POTIONS)
    for item in setup:
        if item in POTIONS:
            index = next(i for i, a in enumerate(state["actions"]) if a.get("potion_kind") == item)
        else:
            index = play_index(state, filler.index(item) + 1)
        state = env.step(index)
    enemy, = state["enemies"]
    player = state["player"]
    checks = {
        "base": True,
        "strength": dict(player["powers"]).get("Strength", 0) > 0,
        "vulnerable": dict(enemy["powers"]).get("Vulnerable", 0) > 0,
        "lost_hp": player["hp"] < 80,
        "block": player["block"] > 0,
        "exhaust": state["exhaust_count"] == 3,
    }
    checks["both"] = checks["strength"] and checks["vulnerable"]
    index = play_index(state, 0)
    held = state["hand"][state["actions"][index]["slot"]]
    if not checks[context] or held["kind"] != card.rstrip("+") or bool(held["upgraded"]) != card.endswith("+"):
        raise ValueError(f"Invalid setup for {card} in {context}")
    if enemy["block"] or enemy["hp"] < 200:
        raise ValueError("Expected an unblocked high-HP target")
    result = measure(env, encoder, state, index)
    if result["won"]:
        raise ValueError("Overkill would censor damage")
    return result


def lethal_probe(env, encoder, card, setup):
    state = env.reset(1, "SHRINKER_BEETLE_WEAK", deck=[card] + setup +
                      ["DefendIronclad"] * (4 - len(setup)), max_energy=4, no_relic=True)
    for i in range(1, len(setup) + 1):
        state = env.step(play_index(state, i))
    return dict(card=card, setup=setup, enemy_hp=state["enemies"][0]["hp"],
                **measure(env, encoder, state, play_index(state, 0)))


def main():
    encoder = RunEncoder().combat
    with Combat() as env:
        cards = [c["kind"] for c in env.list_catalog()["ironclad_cards"] if c["card_type"] == "Attack"]
        mismatches = []
        for kind in cards:
            for suffix in ("", "+"):
                for context in CONTEXTS:
                    card = kind + suffix
                    result = probe(env, encoder, card, context)
                    if result["predicted"] != result["actual"]:
                        mismatches.append(dict(card=card, context=context, **result))
        examples = [lethal_probe(env, encoder, "TwinStrike+", ["TwinStrike+"] * 2),
                    lethal_probe(env, encoder, "Spite+", ["StrikeIronclad+"] * 3)]
    print(json.dumps(dict(bridge_sha256=hashlib.sha256(ENGINE.read_bytes()).hexdigest(),
                          cards=cards, contexts=CONTEXTS, tests=len(cards) * 2 * len(CONTEXTS),
                          by_card=Counter(x["card"].rstrip("+") for x in mismatches),
                          by_context=Counter(x["context"] for x in mismatches),
                          lethal_probes=examples, mismatches=mismatches), indent=2))


if __name__ == "__main__":
    main()
