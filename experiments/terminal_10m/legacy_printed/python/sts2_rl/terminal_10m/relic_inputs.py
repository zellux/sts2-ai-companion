"""F8 relic text and HUD inputs. The lookup is embedded in each checkpoint."""
import numpy as np
import torch
from torch import nn

from .card_text import FIELDS

DISPLAY = 5
STATIC = 75


def display_features(state, count):
    visible = state.get("relic_display")
    out = np.zeros((count, DISPLAY), np.float32)
    if visible is None:
        return out
    if len(visible) != count:
        raise ValueError("misaligned relic display")
    for i, (counter, status, melted) in enumerate(visible):
        out[i] = (counter is not None, (counter or 0) / 10, status == "Active", status == "Disabled", melted)
    return out


class RelicInputs(nn.Module):
    def __init__(self, encoder, width):
        super().__init__()
        size = encoder.vocab_sizes["relic"]
        self.register_buffer("table", torch.zeros(size, STATIC))
        self.register_buffer("shared", torch.zeros(size, len(FIELDS)))
        self.weight = nn.Parameter(torch.zeros(width, STATIC + DISPLAY))

    def install(self, encoder, data):
        fields = data["fields"]
        if (data["schema"] != 1 or data["game_version"] != "v0.111.1" or len(fields) != STATIC
                or len(set(fields)) != STATIC or len(data["relics"]) != 297):
            raise ValueError("unexpected relic catalog")
        table = torch.zeros_like(self.table, device="cpu")
        shared = torch.zeros_like(self.shared, device="cpu")
        for kind, values in data["relics"].items():
            index = encoder.combat.protocol.relic_to_idx[kind]
            attrs = dict(zip(fields, values, strict=True))
            for name in ("Block", "Damage"):
                shared[index, FIELDS.index(name.lower())] = attrs[name] / 20
                attrs[name] = 0
            # Keep binary triggers, bound numeric variables including gold and HP.
            table[index] = torch.tensor([v if k.islower() and k != "ordinal" else v / (5 + abs(v))
                                         for k, v in attrs.items()])
        if not torch.isfinite(table).all() or not torch.isfinite(shared).all():
            raise ValueError("nonfinite relic input")
        self.table.copy_(table)
        self.shared.copy_(shared)

    def forward(self, ids, display, card_weight):
        static = self.table[ids]
        if display is None:
            extra = nn.functional.linear(static, self.weight[:, :STATIC])
        else:
            extra = nn.functional.linear(torch.cat((static, display), dim=-1), self.weight)
        return extra + nn.functional.linear(self.shared[ids], card_weight)
