"""Extra visible inputs. Keep the original feature indices and fallback channels intact."""

import numpy as np

PLAYER_POWERS = (
    "Improvement",
    "Calamity",
    "OneTwoPunch",
    "FreeSkill",
    "RollingBoulder",
    "Gigantification",
    "LightningRod",
)
ENEMY_POWERS = ("Strangle", "PiercingWail", "Poison")
EXTRA = {"combat": len(PLAYER_POWERS), "enemy": 2 + len(ENEMY_POWERS), "hand": 1, "action": 2}


def power_features(creature, names):
    totals = dict.fromkeys(names, 0)
    for key, value in creature["powers"]:
        if key in totals:
            totals[key] += value
    return [value / 10 for value in totals.values()]


def append_visible(obs, combat, actions):
    def extend(key, rows):
        group = obs[key]
        extra = np.asarray(rows, np.float32).reshape(len(group.features), EXTRA[key])
        obs[key] = type(group)(np.concatenate((group.features, extra), axis=1), group.ids)

    if combat is None:
        # The old 7E heuristic stays unchanged. Expose the actual card property directly.
        rows = []
        for a in actions:
            card = a.get("card")
            rows.append([0, card["base_gains_block"] if card else 0])
        extend("action", rows)
        return

    extend("combat", [power_features(combat["player"], PLAYER_POWERS)])
    enemy_rows = []
    for e in sorted(combat["enemies"], key=lambda z: z["id"]):
        if e["hp"] <= 0:
            continue
        powers = dict(e["powers"])
        left = e["wither_cards_left"] if "WitheringPresence" in powers else 0
        enemy_rows.append([left / 6, powers.get("Plow", 0) / 200, *power_features(e, ENEMY_POWERS)])
    extend("enemy", enemy_rows)
    hand = combat["hand"]
    extend("hand", [[c["bound"]] for c in hand])
    extend("action", [[hand[a["slot"]]["bound"] if a["type"] == "play" else 0, 0] for a in actions])
