"""Public combat information. No access to RNG, hidden pile order or engine IDs."""
from collections import Counter
import numpy as np

HISTORY = 4
TOP = 3
TYPES = ("play", "end", "potion", "choose_pick", "choose_done")
PILE_FIELDS = 8
CONTINUES = {"Adaptable", "Infested", "SteamEruption", "Surprise", "Stock"}
PUT_BACK = {"Headbutt", "CosmicIndifference", "ThinkingAhead", "Glimmer", "PhotonCut"}
WIDTHS = dict(combat=4 + TOP * 2 + HISTORY * (len(TYPES) + 3), hand=1, enemy=7, action=6)


def layout(encoder):
    for key, count in WIDTHS.items():
        width, ids = encoder.groups[key]
        if key == "combat":
            ids += ("card",) * (TOP + HISTORY) + ("potion",) * HISTORY
        encoder.groups[key] = width + count, ids


def known_cards(before, after, action, card):
    """Track only deterministic placement and draws verified by public multisets."""
    stack = before.get("_known", ())
    drawn = after["cards_drawn_this_combat"] - before["cards_drawn_this_combat"]
    if drawn < 0 or drawn > before["draw_count"]:
        return ()
    source = (before.get("decision") or {}).get("prompt_source")
    placed = None
    if action["type"] == "choose_pick" and source in {"Card:" + k for k in PUT_BACK}:
        placed = card
    elif action["type"] == "play":
        if card["kind"] in ("Headbutt", "CosmicIndifference") and before["discard_count"] == 1:
            kind, upgrade, *_ = before["pile_details"][1][0]
            placed = dict(kind=kind, upgraded=upgrade)
        elif card["kind"] == "ShiningStrike" or dict(before["player"]["powers"]).get("Rebound", 0):
            placed = card
    if not stack and not placed:
        return ()
    # A shuffle, random insertion, unexpected removal or ambiguous draw forgets the top.
    def counts(c):
        return Counter((k, u) for k, u, *_ in c["pile_details"][0])
    old, new = counts(before), counts(after)
    if drawn and stack and drawn <= len(stack):
        old.subtract(stack[:drawn])
        if any(v < 0 for v in old.values()):
            return ()
    elif drawn:
        return ()
    rest = stack[drawn:]
    if placed and not drawn:
        key = (placed["kind"], placed["upgraded"])
        if new == old + Counter([key]):
            return (key, *rest)[:TOP]
    if old == new and not (action["type"] == "play" and card["kind"] in ("Havoc", "DeepBreath")):
        return rest
    return ()


def advance(state, successor, index):
    c, nxt = state["combat"], successor["combat"]
    if index is None:
        raise ValueError("v4 requires the executed legal action index")
    a = c["actions"][index]
    card = c["hand"][a["slot"]] if a["type"] == "play" else a.get("card", {})
    target = a.get("target")
    positions = sorted(e["id"] for e in c["enemies"])
    rank = (positions.index(target) + 1) / len(positions) if target in positions else 0
    item = (a["type"], card.get("kind"), card.get("upgraded", 0), a.get("potion_kind"), c["round"], rank)
    nxt["_recent"] = (item, *c.get("_recent", ())[:HISTORY - 1])
    nxt["_known"] = known_cards(c, nxt, a, card)


def pile_data(c, table, token):
    """One temporary row per card. Model pools rows before attention."""
    rows, ids = [], []
    if c is not None:
        for i, (name, cards) in enumerate(zip(("draw", "discard", "exhaust"), c["pile_details"], strict=True)):
            if (len(cards) != c[name + "_count"]
                    or [r[0] for r in cards] != c[name + "_pile"] or cards != sorted(cards)):
                raise ValueError("noncanonical or incomplete pile details: " + name)
            for kind, upgrade, cost, x, replay, exhaust, retain, enchant, damage in cards:
                ids.append(table[kind])
                rows.append((i, upgrade, cost / 3, x, replay, exhaust, retain, enchant / 5, damage / 10))
    arr = np.asarray(rows, np.float32).reshape(-1, PILE_FIELDS + 1)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite pile details")
    return token(arr, (np.asarray(ids, dtype=np.int64),))


def append(obs, c, actions, protocol):
    token = type(obs["combat"])
    ids = protocol.card_to_idx
    obs["pile_cards"] = pile_data(c, ids, token)
    rows = {}
    for k, n in WIDTHS.items():
        old = obs[k]
        data = np.zeros((len(old.features), old.features.shape[1] + n), np.float32)
        data[:, :-n] = old.features
        rows[k] = data[:, -n:]
        obs[k] = token(data, old.ids)
    memory = np.zeros((len(rows["combat"]), TOP + 2 * HISTORY), dtype=np.int64)
    obs["combat"] = token(obs["combat"].features, tuple(memory.T))
    if c is None:
        for row, a in zip(rows["action"], actions, strict=True):
            if a.get("card"):
                row[1] = a["card"]["base_gains_block"]
            elif a.get("cards"):
                row[1] = sum(r["base_gains_block"] for r in a["cards"]) / len(a["cards"])
        return
    g = rows["combat"][0]
    g[:4] = (c["plays_this_turn"] / 10, c["lost_hp_this_turn"],
             c["hp_loss_hits_this_combat"] / 10, c["cards_drawn_this_combat"] / 50)
    for j, (kind, up) in enumerate(c.get("_known", ())):
        memory[0, j] = ids[kind]
        g[4 + 2*j:6 + 2*j] = (1, up)
    for j, (typ, kind, up, potion, turn, rank) in enumerate(c.get("_recent", ())):
        pos = 4 + 2 * TOP + j * (len(TYPES) + 3)
        g[pos + TYPES.index(typ)] = 1
        g[pos + len(TYPES):pos + len(TYPES) + 3] = (up, turn == c["round"], rank)
        memory[0, TOP + j] = ids[kind] if kind else 0
        memory[0, TOP + HISTORY + j] = protocol.potion_to_idx[potion] if potion else 0

    for row, card in zip(rows["hand"], c["hand"], strict=True):
        row[0] = card["bound"]
    enemies = sorted((e for e in c["enemies"] if e["hp"] > 0), key=lambda e: e["id"])
    blockers = set()
    continuing = set()
    for row, e in zip(rows["enemy"], enemies, strict=True):
        powers = dict(e["powers"])
        if "WitheringPresence" in powers:
            left = e["wither_cards_left"]
            if not 1 <= left <= 6:
                raise ValueError("Wither countdown out of range")
            row[0] = left / 6
        row[1] = powers.get("Plow", 0) / 200
        if "Minion" not in powers:
            blockers.add(e["id"])
        if CONTINUES.intersection(powers):
            continuing.add(e["id"])
            row[2] = 1
        if e["monster_id"] == "TEST_SUBJECT":
            phase = 3 if "Nemesis" in powers else 2 if "PainfulStabs" in powers else 1
            row[2 + phase] = 1
            row[6] = (3 - phase) / 2
    for i, (row, a) in enumerate(zip(rows["action"], actions, strict=True)):
        if a["type"] == "choose_pick":
            row[0] = a["card"]["bound"]
        if a["type"] != "play":
            continue
        row[0] = c["hand"][a["slot"]]["bound"]
        target = a["target"]
        # Keep legacy action[24] (target HP depletion). These are public
        # single-target preview estimates, never a simulated future outcome.
        if target is not None and obs["action"].features[i, 24]:
            row[2] = target in continuing
            row[3] = target not in continuing
            row[4] = blockers == {target} and not continuing
            row[5] = bool((blockers | continuing) - {target})
