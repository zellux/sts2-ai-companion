"""Append-only terminal inputs. Keep the frozen 7E teacher protocol unchanged."""
import json

import numpy as np

from ..stage7_opt.protocol_7c import _signed_hash_add
from .identities import STRIKES
from .event_inputs import ROLES, SCALES, resolve
from .input_catalog import PATH


class Inputs:
    def __init__(self, protocol, event_offers=False):
        self.version = 3 if event_offers else 2
        self.role_tables = {role: getattr(protocol, name + "_to_idx") for role, name in ROLES.items()}
        extra = json.loads(PATH.read_text())
        self.cards = len(protocol.card_to_idx)
        self.potions = len(protocol.potion_to_idx)
        # Each RunEncoder owns a freshly loaded protocol.
        for key, table in (("cards", protocol.card_to_idx), ("potions", protocol.potion_to_idx)):
            for name in extra[key]:
                table[name] = len(table)
        self.new_strikes = set(extra["cards"]).intersection(STRIKES)
        self.powers = {k: i for i, k in enumerate(extra["powers"])}
        self.events = {k: i for i, k in enumerate(extra["events"])}
        self.scale = protocol.norm["power_scale"]
        self.extra = dict(combat=len(self.powers), enemy=len(self.powers), hand=3,
                          action=3 + len(self.events) + 32 + 2)

    def layout(self, encoder):
        # Deck/pile widths grew inside the base encoders. Move the new bins
        # behind the entire historical vector, including position indicators.
        self.deck = encoder.macro.base_state_dim - encoder.combat.num_cards
        self.order = {}
        for key, start in (("run", self.deck), ("pile", 0)):
            size = encoder.groups[key][0]
            a, b = start + self.cards, start + encoder.combat.num_cards
            self.order[key] = np.r_[:a, b:size, a:b]
        for name, count in self.extra.items():
            width, ids = encoder.groups[name]
            encoder.groups[name] = width + count, ids

        if self.version >= 3:
            width, ids = encoder.groups["action"]
            encoder.groups["action"] = (width + len(SCALES), (*ids[:-2], *ROLES.values(), *ids[-2:]))

    def event_rows(self, state):
        for i, action in enumerate(state["actions"]):
            if self.version >= 5 and action["type"] == "swap_potion":
                slot = action["discard_slot"]
                held = {p["slot"]: p["kind"] for p in state["potions"]}
                if (held.get(slot) != action["discard_kind"]
                        or action["via"] not in ("claim_reward", "buy_potion")):
                    raise ValueError("invalid potion exchange")
                # Use the existing distinct give/get potion embeddings as well
                # as the ordinary potion ID on the underlying claim/buy.
                ids = [0] * len(ROLES)
                for role, key in (("give_potion", "discard_kind"), ("get_potion", "kind")):
                    value = self.role_tables[role].get(action[key], 0)
                    if value < 2:
                        raise ValueError(f"unknown {role} in swap")
                    ids[list(ROLES).index(role)] = value
                yield i, [0] * len(SCALES), ids
                continue
            if action["type"] != "event_option":
                continue
            fields = resolve(action, state)
            ids = []
            for role, table in self.role_tables.items():
                present = role in fields
                value = fields.pop(role, None)
                if role in action["offer"] and value is None:
                    raise ValueError(f"unexpected {role} in {action['text_key']}")
                if present and table.get(value, 0) < 2:
                    raise ValueError(f"unknown {role} {value}")
                ids.append(0 if value is None else table[value])
            yield i, [fields.get(k, 0) / scale for k, scale in SCALES.items()], ids

    def append(self, obs, combat, actions, event_rows):
        for key, order in self.order.items():
            token = obs[key]
            if len(token.features):
                obs[key] = type(token)(token.features[:, order], token.ids)

        def extend(key):
            token = obs[key]
            n, width = token.features.shape
            data = np.zeros((n, width + self.extra[key]), np.float32)
            data[:, :width] = token.features
            obs[key] = type(token)(data, token.ids)
            return data[:, width:]

        def powers(row, unit):
            # Retain the clipped aggregate in the old channel for parity.
            for kind, amount in unit.get("powers", []):
                if kind in self.powers:
                    row[self.powers[kind]] += amount / self.scale

        def card_flags(row, card):
            row[:3] = (card.get("target_type") == "AnyPlayer", "Eternal" in card.get("keywords", ()),
                       card["kind"] in self.new_strikes)

        candidates = extend("action")
        if self.version >= 3:
            t = obs["action"]
            values = np.zeros((len(actions), len(SCALES)), np.float32)
            ids = np.zeros((len(ROLES), len(actions)), np.int64)
            for i, row, roles in event_rows:
                values[i], ids[:, i] = row, roles
            obs["action"] = type(t)(np.concatenate((t.features, values), axis=1),
                                    (*t.ids[:-2], *ids, *t.ids[-2:]))
        if self.version >= 5:
            end = -len(SCALES)
            candidates = obs['action'].features[:, end-self.extra['action']:end]
        if combat is not None:
            powers(extend("combat")[0], combat["player"])
            enemies = sorted((e for e in combat["enemies"] if e["hp"] > 0), key=lambda e: int(e["id"]))
            for row, unit in zip(extend("enemy"), enemies, strict=True):
                powers(row, unit)
            hand = combat["hand"]
            for row, card in zip(extend("hand"), hand, strict=True):
                card_flags(row, card)
            for row, action in zip(candidates, actions, strict=True):
                if action["type"] == "play":
                    card_flags(row, hand[action["slot"]])
                elif action["type"] == "choose_pick":
                    card_flags(row, action["card"])
        else:
            special = {a["reward_index"] for a in actions if a.get("reward_kind") == "special_card"
                       and a["type"] == "claim_reward" and "reward_index" in a}
            for row, action in zip(candidates, actions, strict=True):
                if action.get("card"):
                    card_flags(row, action["card"])
                if action["type"] == "event_option" and action.get("event_id") in self.events:
                    row[3 + self.events[action["event_id"]]] = 1
                if action["type"] == "skip_reward":
                    row[-2] = action.get("reward_index") in special
                row[-1] = action["type"] == "swap_potion"
                # Variable-length bundles and alternatives have no single entity ID.
                offset = 3 + len(self.events)
                for card in action.get("cards", []):
                    _signed_hash_add(row, offset, 32, f"bundle:{card['kind']}:{card.get('upgraded', 0)}")
                if action["type"] == "card_alternative":
                    _signed_hash_add(row, offset, 32, f"alt:{action.get('alt_kind')}")
                if row[-1] or (action["type"] == "skip_reward" and action.get("reward_kind") == "potion"):
                    _signed_hash_add(row, offset, 32, f"potion:{action.get('kind')}:{action.get('discard_kind')}")
