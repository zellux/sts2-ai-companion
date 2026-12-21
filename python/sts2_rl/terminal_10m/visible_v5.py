"""F8 v5. Public information only. No private instance numbers or future moves."""
from collections import Counter
from functools import lru_cache
import math
import hashlib
import numpy as np
from . import visible_v4 as v4

EXTRA = dict(run=256, combat=128, hand=48, enemy=80, pile=48, action=80)


def layout(encoder):
    v4.layout(encoder)
    for key, count in EXTRA.items():
        width, ids = encoder.groups[key]
        encoder.groups[key] = width + count, ids


@lru_cache(maxsize=32768)
def _code(label, size):
    # Four distinct bins in separate banks. Never use Python's randomized hash.
    digest = hashlib.blake2b(label.encode(), digest_size=4).digest()
    return tuple(b * (size // 4) + v % (size // 4) for b,v in enumerate(digest))


def tag(vec, label, scale=0.5):
    for i in _code(label, len(vec)):
        vec[i] += scale


def known(before, after, a, card):
    """Keep a verified public prefix, treating ambiguous duplicate removals conservatively."""
    prior = before.get("_known", ())
    drawn = after["cards_drawn_this_combat"] - before["cards_drawn_this_combat"]
    kind = card.get("kind")
    potion = a.get("potion_kind")
    since = after.get("draws_since_shuffle")
    if since is not None:
        # Perfect Fit guarantees first position only when unambiguous.
        markers = [m.split(":") for m in after["pile_modifiers"][0] if ":e:PerfectFit:" in m]
        if since == 0 and len(markers) == 1 and (potion == "BottledPotential" or kind == "DeepBreath"):
            return ((markers[0][0],int(markers[0][1])),)
        return ()
    if (drawn < 0 or drawn > before["draw_count"] or kind == "DeepBreath"
            or potion in ("BottledPotential", "DistilledChaos")):
        return ()
    old, new = (Counter((k, u) for k, u, *_ in c["pile_details"][0]) for c in (before, after))
    source = (before.get("decision") or {}).get("prompt_source")
    if not drawn and prior and a["type"] == "choose_pick" and source in (
            "Card:SecretTechnique", "Card:SecretWeapon", "Card:Anointed"):
        key = (kind, card["upgraded"])
        if old == new + Counter([key]):
            if key not in prior:
                return prior
            j = prior.index(key)
            return prior[:j] + prior[j+1:] if old[key] == 1 else prior[:j]
    if kind == "Havoc" and a["type"] == "play" and prior and not drawn:
        if old == new + Counter([prior[0]]):
            return prior[1:]
        return ()
    if drawn and a["type"] == "choose_pick" and source in ("Card:Headbutt", "Card:CosmicIndifference"):
        # Iron Club can draw immediately after placement. Only preserve the
        # remaining prefix when the public draw-pile delta verifies consumption.
        if drawn <= len(prior)+1 and old == new + Counter(prior[:drawn-1]):
            return prior[drawn-1:]
        return ()
    if a["type"] == "play" and kind == "ThinkingAhead" and not after.get("decision"):
        # A sole other card is automatically placed when draw is blocked.
        others = [c for i,c in enumerate(before["hand"]) if i != a["slot"]]
        if not drawn and len(others) == 1:
            key = (others[0]["kind"], others[0]["upgraded"])
            if new == old + Counter([key]):
                return (key, *prior)[:v4.TOP]
    if a["type"] == "play" and not drawn:
        powers = dict(before["player"]["powers"])
        used = sum(t in ("Attack", "Skill") for _,t in before["turn_plays"])
        if powers.get("Nostalgia", 0) > used and card["card_type"] in ("Attack", "Skill"):
            key = (kind, card["upgraded"])
            if new == old + Counter([key]):
                return (key, *prior)[:v4.TOP]
    return v4.known_cards(before, after, a, card)


def intent_key(enemy):
    return tuple((i["kind"], tuple(i.get("attack") or ())) for i in enemy["intents"])


def advance(state, nxt, index):
    if nxt["phase"] != "combat":
        return
    c = nxt["combat"]
    if state["phase"] != "combat":
        if "public_map" in state:
            row = np.zeros(EXTRA["run"],np.float32)
            world(row, state)
            c["_map_memory"] = row[128:].tolist()
        return
    c["_map_memory"] = state["combat"].get("_map_memory", [0.0]*128)
    prev = state["combat"]
    v4.advance(state, nxt, index)
    a = prev["actions"][index]
    card = prev["hand"][a["slot"]] if a["type"] == "play" else a.get("card") or {}
    c["_known"] = known(prev, c, a, card)
    history = prev.get("_enemy_history", {}).copy()
    if prev["round"] != c["round"]:
        for enemy in prev["enemies"]:
            key = str(enemy["id"]) + "/" + enemy["monster_id"]
            history[key] = (*history.get(key, ()), intent_key(enemy))
    c["_enemy_history"] = history


def candidate_id(row, idx):
    # Keep exact IDs in new columns without activating unrelated learned roles.
    if not 2 <= idx < 32768:
        raise ValueError("invalid candidate item ID")
    row[:15] = [(idx >> k) & 1 for k in range(15)]


def card_fields(row, card):
    enchant = card.get("enchant")
    aff = card.get("affliction")
    row[:9] = (card.get("replays", 0), card.get("glow", False), card.get("exhaust_next", False),
               card.get("counter", 0)/10, bool(aff), aff[1] if aff else 0, bool(enchant),
               enchant[2] / 5 if enchant else 0, enchant[3] / 10 if enchant else 0)
    if aff:
        tag(row[12:48], "aff:"+aff[0])
    if enchant:
        tag(row[12:48], f"ench:{enchant[0]}:{enchant[1]}")
    if card["kind"] == "EvilEye":
        row[9] = 2 if card.get("glow") else 1


def counters(row, unit):
    for name, amount, val in unit["public_counters"]:
        tag(row[16:], f"{name}:{amount}:{val}")
        if name in ("Panache", "Automation"):
            row[int(name == "Automation")] += val/5
        if name == "Surrounded":
            row[2:4] = (val == "Left", val == "Right")
        if name == "Reattach":
            row[4] = val


def world(row, s):
    # Separate deck and map sketches. Coordinates and edges are public.
    row[0] = s["removals"]/5
    for card in s["deck"]:
        if card["upgraded"] or card["enchant"] or card["counter"]:
            tag(row[32:128], f'{card["kind"]}:{card["upgraded"]}:{card["enchant"]}:{card["counter"]}')
    nodes = s["public_map"]
    norm = 1 / math.sqrt(max(1, len(nodes)))
    for x,y,k,edges,visited,quest,coat in nodes:
        tag(row[128:], f'{x},{y}:{k}:{edges}', norm)
        if visited or quest or coat:
            tag(row[128:], f'{x},{y}:{visited}{quest}{coat}')
    sel = s.get("selection")
    if s["phase"] == "card_select" and not sel:
        raise ValueError("missing selection context")
    if sel:
        prompt = sel["prompt"]
        row[1:5] = (1, sel["min"]/10, sel["max"]/10, len(sel["picked"])/10)
        for i,key in enumerate(("Upgrade","Remove","Transform","Enchant","ChooseACard")):
            row[5+i] = prompt == f"Shared({key})"
        tag(row[32:128], prompt)
        tag(row[32:128], str(sel["detail"]))
        for idx, card in sel["picked"]:
            tag(row[32:128], f'pick:{idx}:{card["kind"]}:{card["upgraded"]}')
    return {tuple(n[:2]): n for n in nodes}


def append(obs, state, c, actions, protocol):
    v4.append(obs, c, actions, protocol)
    rows = {}
    for key, width in EXTRA.items():
        old = obs[key]
        expanded = np.zeros((len(old.features),old.features.shape[1]+width),np.float32)
        expanded[:, :-width] = old.features
        obs[key] = type(old)(expanded, old.ids)
        rows[key] = expanded[:, -width:]
    if c is None:
        nodes = world(rows["run"][0], state)
        selected = dict(state.get("selection",{}).get("picked", ()))
        for row, a in zip(rows["action"], actions, strict=True):
            if a["type"] == "swap_potion":
                row[53:56] = (1, (a["discard_slot"] + 1) / 5, a["via"] == "buy_potion")
            elif a["type"] == "skip_reward" and a.get("reward_kind") == "potion":
                # The only record of a blocked reward can be the skip action.
                # The original potion embedding is used for taking or using a potion.
                # Reusing it here would change the meaning of a learned skip.
                candidate_id(row, protocol.potion_to_idx[a["kind"]])
                row[15] = 1
            elif a["type"] == "select_bundle":
                # Scroll Boxes presents three cards. Preserve exact public IDs
                # and upgrades even when the legacy bundle sketches collide.
                cards = sorted((protocol.card_to_idx[c["kind"]], int(c["upgraded"])) for c in a["cards"])
                if len(cards) != 3:
                    raise ValueError("unexpected Scroll Boxes bundle size")
                for j, (idx, upgrade) in enumerate(cards):
                    start = 16 * j
                    candidate_id(row[start:], idx)
                    row[start + 15] = upgrade
            elif a["type"] == "event_option":
                tag(row[56:], "event:" + a["event_id"] + "/" + a["text_key"])
            if a.get("card"):
                card_fields(row, a["card"])
            if "reward_index" in a:
                row[48] = (a["reward_index"]+1)/10
            if a["type"] == "deselect_card":
                card = selected[a["index"]]
                tag(row[48:], f'{card["kind"]}:{card["upgraded"]}')
                card_fields(row, card)
            if a["type"] == "choose_node":
                x,y = a["col"], a["row"]
                node = nodes.get((x,y))
                row[49:53] = (x/8, y/18, bool(node and node[5]), bool(node and node[6]))
                if node:
                    for edge in node[3]:
                        tag(row[56:], f'edge:{edge}')
        return
    if "_map_memory" in c:
        rows["run"][0,128:] = c["_map_memory"]
    g = rows["combat"][0]
    counters(g[:48], c["player"])
    turns = Counter(t for _,t in c["turn_plays"])
    g[5:11] = (c["turn_exhaust"]/5, c["turn_discard"]/5, c["live_gold"]/250,
               turns["Attack"]/5, turns["Skill"]/5, turns["Power"]/5)
    if c.get("decision"):
        tag(g[48:80], c["decision"]["prompt_source"])
    if len(c["pile_modifiers"]) != 3:
        raise ValueError("incomplete pile modifiers")
    for j,mods in enumerate(c["pile_modifiers"]):
        for mod in mods:
            tag(rows["pile"][j], mod)
    for row,card in zip(rows["hand"],c["hand"],strict=True):
        card_fields(row,card)
    enemies = sorted(c["enemies"],key=lambda e:e["id"])
    live = [e for e in enemies if e["hp"]>0]
    for enemy in enemies:
        if enemy["hp"] <= 0:
            g[11] += 1
            if enemy["monster_id"] == "TEST_SUBJECT":
                g[12] = 1
            if "Reattach" in dict(enemy["powers"]):
                g[13] += 1
            tag(g[80:], f'dead:{enemy["monster_id"]}:{enemy["powers"]}:{enemy["public_counters"]}')
    for j,(row,enemy) in enumerate(zip(rows["enemy"],live,strict=True)):
        if "Reattach" in dict(enemy["powers"]):
            obs["enemy"].features[j,-EXTRA["enemy"]-5] = 1
        counters(row,enemy)
        hist = c.get("_enemy_history",{}).get(str(enemy["id"]) + "/" + enemy["monster_id"], ())
        for intent in set(hist):
            tag(row[16:], f'seen:{intent}')
        for j,intent in enumerate(reversed(hist[-3:])):
            tag(row[16:], f'prior{j}:{intent}')
    blockers = {e["id"] for e in live if "Minion" not in dict(e["powers"])}
    cont = {e["id"] for e in enemies if (v4.CONTINUES | {"Reattach"}).intersection(dict(e["powers"]))}
    if any(e["hp"] > 0 and "Reattach" in dict(e["powers"]) for e in enemies):
        # The last living segment dies for good. Downed segments alone cannot revive it.
        if len(live) == 1:
            cont -= {e["id"] for e in enemies if "Reattach" in dict(e["powers"])}
    for i,(row,a) in enumerate(zip(rows["action"], actions, strict=True)):
        if a["type"] == "play":
            card = c["hand"][a["slot"]]
            card_fields(row,card)
            target = a.get("target")
            if target is not None and obs["action"].features[i,24]:
                obs["action"].features[i,-EXTRA["action"]-4:-EXTRA["action"]] = (target in cont, target not in cont,
                    blockers == {target} and not cont, bool((blockers|cont)-{target}))
        elif a["type"] == "choose_pick":
            card_fields(row,a["card"])
