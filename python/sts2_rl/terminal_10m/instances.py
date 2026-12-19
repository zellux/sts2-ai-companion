"""Combat-local identity, assigned only when a card becomes visible."""
import numpy as np
import torch
from torch import nn


GROUPS = ("hand", "turn_hand", "action", "history")


def visible_ids(state):
    combat = state["combat"]
    mapping = state.get("_card_instances", {}).copy()

    def identify(raw):
        return 0 if raw is None else mapping.setdefault(raw, len(mapping) + 1)

    hand = [identify(card.get("id")) for card in combat["hand"]]
    actions = np.zeros(len(combat["actions"]), np.int64)
    for i, action in enumerate(combat["actions"]):
        if action["type"] == "play":
            actions[i] = hand[action["slot"]]
        elif action["type"] == "choose_pick":
            actions[i] = identify(action.get("card_id", action["card"].get("id")))
    return mapping, np.asarray(hand, np.int64), actions


class InstanceProjection(nn.Module):
    """One shared code per visible instance. Zero is padding or no card."""
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, 32))
        self.register_buffer("bits", 1 << torch.arange(32), persistent=False)

    def forward(self, ids):
        # Odd multiplication permutes 32-bit labels without collisions or a learned
        # ordering. The shared projection starts at zero for checkpoint parity.
        mixed = ids.unsqueeze(-1) * 2654435761
        code = (mixed.bitwise_and(self.bits) != 0).float()
        return nn.functional.linear(code, self.weight)
