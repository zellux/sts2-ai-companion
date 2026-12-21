"""Send visible game display values through the training bridge's preview code."""
import json
import subprocess

from combat import ENGINE


def with_previews(combat):
    """Copy the wire records so StableDecision can still compare unchanged packets."""
    hand = [dict(card) for card in combat["hand"]]
    actions = [dict(a) for a in combat["actions"]]
    enemies = {e["id"]: e for e in combat["enemies"]}
    rows, destinations = [], []

    def add(record, card, target=None):
        enemy = enemies[target] if target is not None else None
        vulnerable = enemy is not None and dict(enemy["powers"]).get("Vulnerable", 0) > 0
        rows.append(dict(kind=card["kind"], vars=record.pop("preview_vars"),
                         vulnerable_target=vulnerable))
        destinations.append(record)

    for card in hand:
        add(card, card)
    for action in actions:
        if action["type"] == "play":
            card = hand[action["slot"]]
            if card["id"] != action["card_id"]:
                raise ValueError("Play action does not match visible card")
            add(action, card, action["target"])
        elif action["type"] == "choose_pick":
            action["card"] = dict(action["card"])
            add(action["card"], action["card"])

    request = dict(op="live_previews", hand_size=len(hand), exhaust_count=combat["exhaust_count"],
                   lost_hp_this_turn=combat["lost_hp_this_turn"], rows=rows)
    result = subprocess.run([str(ENGINE)], input=json.dumps(request) + "\n", text=True,
                            capture_output=True, check=True, timeout=2)
    reply = json.loads(result.stdout)
    if "error" in reply:
        raise ValueError(f"Rebuild combat-bridge for live previews: {reply['error']}")
    for record, preview in zip(destinations, reply["previews"], strict=True):
        record["preview"] = preview
    return dict(combat, hand=hand, actions=actions)
