"""Visible decision history. Each successor owns its own immutable event window."""
from __future__ import annotations

import numpy as np

WINDOW = 32
# Summary flag, age, four counters, action kind (5), upgrade, target rank,
# round boundary, player HP delta, HP loss hits, then the five observed effects.
WIDTH = 21
EFFECTS = 5
DAMAGE_SCALES = (20., 10., 2.)  # HP lost, block absorbed, events. Lethal uses BCE.
# Absolute round, rounds ago, current round, previous round.
TIME = 4
SNAPSHOTS = ("combat", "enemy", "hand")


def time_features(turn, now):
    return (turn / 10, (now - turn) / 10, turn == now, turn == now - 1)


def frames(state, obs):
    """First decision of each round, plus the last visible state before enemy resolution."""
    saved = state.get("_frames", ())
    if state["phase"] != "combat":
        return ()
    turn = state["combat"]["round"]
    if not saved or saved[-1][0] != turn:
        saved = (*saved, (turn, False, {name: obs[name] for name in SNAPSHOTS}))
    return saved


def snapshot_tokens(saved, now, name, width, vocab):
    parts = [(turn, end, groups[name]) for turn, end, groups in saved if name in groups]
    n = sum(len(group.features) for _, _, group in parts)
    features = np.empty((n, width), np.float32)
    ids = tuple(np.empty(n, np.int64) for _ in vocab)
    offset = 0
    for turn, end, group in parts:
        span = slice(offset, offset + len(group.features))
        features[span, :TIME + 1] = (*time_features(turn, now), end)
        features[span, TIME + 1:] = group.features
        for dest, src in zip(ids, group.ids, strict=True):
            dest[span] = src
        offset = span.stop
    return features, ids


def advance(before, index, after, action_tokens, *, turn_obs=None):
    """Record a resolved transition only on its successor. Return training targets separately."""
    if before["phase"] != "combat" or after["phase"] != "combat":
        return None
    a, b = before["combat"], after["combat"]
    if a["encounter"] != b["encounter"] or b["round"] < a["round"]:
        return None
    enemies = {e["id"]: e["hp"] for e in b["enemies"]}
    pairs = [(e["hp"], enemies.get(e["id"])) for e in a["enemies"] if e["hp"] > 0]
    damage = sum(max(0, hp - max(0, new)) for hp, new in pairs if new is not None)
    kill = any(new is not None and new <= 0 for _, new in pairs)
    effects = (damage / 20, (b["player"]["block"] - a["player"]["block"]) / 20,
               (b["energy"] - a["energy"]) / 3,
               (b["cards_drawn_this_combat"] - a["cards_drawn_this_combat"]) / 5, float(kill))
    boundary = a["round"] != b["round"]
    row = action_tokens.features[index]
    event = (int(action_tokens.ids[0][index]), int(action_tokens.ids[2][index]),
             (*row[:5], row[10], row[-1], boundary,
              (b["player"]["hp"] - a["player"]["hp"]) / 20,
              (b["hp_loss_hits_this_combat"] - a["hp_loss_hits_this_combat"]) / 5, *effects))
    if turn_obs is not None:
        # Reuse already masked visible tokens. Never attach the successor to the source.
        event = (*event, a["round"])
        if len(action_tokens.ids) == 4:
            event = (*event, int(action_tokens.ids[3][index]))
        saved = frames(before, turn_obs)
        if boundary:
            saved = (*saved, (a["round"], True, {k: turn_obs[k] for k in ("combat", "enemy")}))
    after["_events"] = (*before.get("_events", ()), event)[-WINDOW:]
    if turn_obs is not None:
        first_turn = after["_events"][0][3]
        after["_frames"] = tuple(frame for frame in saved if frame[0] >= first_turn)
        return None
    if boundary or any(new is None for _, new in pairs) or b["decision"] is not None or a["decision"] is not None:
        return None
    return effects


def tokens(state, *, f6=False, card_instances=False):
    combat = state.get("combat")
    events = state.get("_events", ())
    n = len(events) + 1 if combat else 0
    rows = np.zeros((n, WIDTH + (TIME if f6 else 0)), np.float32)
    cards = np.zeros(n, np.int64)
    potions = np.zeros(n, np.int64)
    instances = np.zeros(n, np.int64) if card_instances else None
    if combat:
        rows[0, :6] = (1, 0, combat["lost_hp_this_turn"], combat["hp_loss_hits_this_combat"] / 10,
                       combat["plays_this_turn"] / 10, combat["cards_drawn_this_combat"] / 50)
        if f6:
            rows[0, WIDTH:] = time_features(combat["round"], combat["round"])
        for i, event in enumerate(events, 1):
            card, potion, features = event[:3]
            if f6:
                rows[i, WIDTH:] = time_features(event[3], combat["round"])
            if instances is not None:
                instances[i] = event[4]
            cards[i], potions[i] = card, potion
            rows[i, 1] = (n - i) / WINDOW
            rows[i, 6:WIDTH] = features
    return rows, (cards, potions) if instances is None else (cards, potions, instances)


def attack_outcome(combat, index, successor, trace):
    """Same-round trace only. Never infer a kill from a missing enemy alone."""
    action = combat["actions"][index]
    if action["type"] != "play" or combat["hand"][action["slot"]]["card_type"] != "Attack":
        return None
    target = action.get("target")
    hp = next((e["hp"] for e in combat["enemies"] if e["id"] == target), None)
    if not hp:
        return None
    hits = [h for h in trace if h["receiver"] == target]
    remaining = next((e["hp"] for e in successor.get("enemies", []) if e["id"] == target), None)
    if remaining is None:
        if sum(h["hp_lost"] for h in hits) < hp:
            return None
        remaining = 0
    raw = (max(0, hp - max(0, remaining)), sum(h["blocked"] for h in hits), len(hits))
    return (*(v / s for v, s in zip(raw, DAMAGE_SCALES, strict=True)), float(remaining <= 0))
