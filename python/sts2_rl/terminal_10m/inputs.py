"""Append-only terminal inputs. Keep the frozen 7E teacher protocol unchanged."""
import json

import numpy as np

from ..stage7_opt.protocol_7c import _signed_hash_add
from .identities import STRIKES
from .input_catalog import PATH


class Inputs:
    def __init__(self, protocol):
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

    def append(self, obs, combat, actions):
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
