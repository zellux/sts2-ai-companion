"""Visible run history, separate from the within-fight action window."""
from functools import lru_cache
from zlib import crc32

import numpy as np
import torch
from torch import nn

EVENTS = 16
FIGHTS = 5
WIDTH = 12


def advance(before, index, after):
    """Store immutable prefixes on successors, including terminal transitions."""
    choices = before.get("_event_choices", ())
    fights = before.get("_fights", ())
    old, new = before["phase"], after["phase"]
    floor = before["total_floor"]
    if old != "combat":
        action = before["actions"][index]
        if action["type"] in ("event_option", "ancient_option"):
            event = dict(act=before["act_index"], floor=floor, combats=len(fights),
                         event_id=action.get("event_id") or action["type"],
                         option=action.get("index", index), tag=action.get("tag", ""),
                         text_key=action.get("text_key") or action.get("relic_id", ""))
            choices = (*choices, event)

    previous_hp = before.get("_entry_hp", before["hp"])
    lost = after.pop("_combat_hp_lost", None)
    if lost is not None or (old == "combat" and new != "combat"):
        # A fight can also end immediately on entry, before any player action.
        combat = before.get("combat") or {}
        fight = dict(act=before["act_index"], floor=floor if old == "combat" else after["total_floor"],
                     encounter=combat.get("encounter", ""), room=combat.get("room", ""),
                     hp_lost=lost, hp_delta=after["hp"] - previous_hp)
        fights = (*fights, fight)
    if new == "combat":
        after["_entry_hp"] = previous_hp if old == "combat" and lost is None else before["hp"]
    after["_event_choices"] = choices
    after["_fights"] = fights


@lru_cache(maxsize=4096)
def identifier(text):
    # Stable across worker processes. Zero denotes no identity.
    return crc32(text.encode()) if text else 0


def tokens(state):
    events = state.get("_event_choices", ())[-EVENTS:]
    all_fights = state.get("_fights", ())
    fights = all_fights[-FIGHTS:]
    floor = state["total_floor"]
    n = len(events) + len(fights)
    rows = np.zeros((n, WIDTH), np.float32)
    ids = np.zeros((2, n), np.int64)
    for i, event in enumerate(events):
        ids[0, i] = identifier(event["event_id"])
        ids[1, i] = identifier(f'{event["event_id"]}|{event["tag"]}|{event["text_key"]}|{event["option"]}')
        rows[i, :7] = (1, 0, event["act"]/3, event["floor"]/51, (floor-event["floor"])/51,
                       (len(all_fights)-event["combats"])/30, (len(events)-i)/EVENTS)
    for i, fight in enumerate(fights):
        pos = len(events) + i
        ids[0, pos] = identifier(fight["encounter"])
        age = len(fights)-i-1
        rows[pos] = (0, 1, fight["act"]/3, fight["floor"]/51, (floor-fight["floor"])/51,
                     age/30, age/FIGHTS, fight["hp_lost"] is not None, (fight["hp_lost"] or 0)/50,
                     fight["hp_delta"]/50, fight["room"] == "Elite", fight["room"] == "Boss")
    return rows, tuple(ids)


class RunMemory(nn.Module):
    """Pool past IDs and outcomes into the run token without changing old attention masks."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer("bits", 1 << torch.arange(32), persistent=False)
        with torch.random.fork_rng(devices=[]):
            self.encode = nn.Sequential(nn.Linear(WIDTH + 64, 64), nn.SiLU())
        self.weight = nn.Parameter(torch.zeros(width, 64))

    def forward(self, group):
        bits = [(ids[..., None].bitwise_and(self.bits) != 0).float() for ids in group.ids]
        hidden = self.encode(torch.cat((group.features, *bits), dim=-1))
        summed = (hidden * group.mask[..., None]).sum(1, keepdim=True)
        scale = group.mask.sum(1, keepdim=True).clamp_min(1).float().sqrt()
        return nn.functional.linear(summed / scale[..., None], self.weight)
