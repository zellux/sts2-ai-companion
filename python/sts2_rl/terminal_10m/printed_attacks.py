"""Static attack clauses for starter and draftable Ironclad attacks.

Values follow sts2-core content/cards, before combat and relic modifiers.
A clause describes a dependency without checking the current board.
"""
from dataclasses import dataclass

import torch
from torch import nn

from .history import TIME


Value = int | tuple[int, int]
RULES = ("target_vulnerable", "hurt_this_turn", "hp_loss_count", "energy_x",
         "cards_exhausted", "owner_block", "exhaust_size", "vulnerable_stacks",
         "strike_count", "growth", "consume_attack")


@dataclass(frozen=True)
class Attack:
    damage: Value
    hits: Value = 1
    rule: str = ""
    conditional_hits: Value = 0
    scaling: Value = 0
    target: str = "single"

    def features(self, upgraded):
        def select(v):
            return v[upgraded] if isinstance(v, tuple) else v
        return (1., select(self.damage) / 20, select(self.hits) / 3,
                select(self.conditional_hits) / 3, select(self.scaling) / 10,
                float(self.target == "all"), float(self.target == "random"),
                *(float(self.rule == rule) for rule in RULES))


ATTACKS = {
    "StrikeIronclad": Attack((6, 9)),
    "Bash": Attack((8, 10)),
    "Anger": Attack((6, 8)),
    "AshenStrike": Attack(6, rule="exhaust_size", scaling=(3, 4)),
    "Bludgeon": Attack((32, 42)),
    "BodySlam": Attack(0, rule="owner_block", scaling=1),
    "Breakthrough": Attack((9, 13), target="all"),
    "Bully": Attack(4, rule="vulnerable_stacks", scaling=(2, 3)),
    "Cinder": Attack((18, 24)),
    "Conflagration": Attack(2, (4, 5), target="all"),
    "Dismantle": Attack((8, 10), rule="target_vulnerable", conditional_hits=2),
    "Feed": Attack((10, 12)),
    "FiendFire": Attack((7, 10), 0, "cards_exhausted"),
    "FightMe": Attack((5, 6), 2),
    "Headbutt": Attack((9, 12)),
    "Hemokinesis": Attack((15, 20)),
    "HowlFromBeyond": Attack((18, 24), target="all"),
    "IronWave": Attack((5, 7)),
    "Mangle": Attack((20, 26)),
    "MoltenFist": Attack((10, 14)),
    "PactsEnd": Attack((18, 24), target="all"),
    "PerfectedStrike": Attack(6, rule="strike_count", scaling=(2, 3)),
    "Pillage": Attack((6, 9)),
    "PommelStrike": Attack((9, 10)),
    "Rampage": Attack(10, rule="growth", scaling=(5, 10)),
    "SetupStrike": Attack((7, 9)),
    "Spite": Attack(5, rule="hurt_this_turn", conditional_hits=(2, 3)),
    "Stomp": Attack((12, 15), target="all"),
    "SwordBoomerang": Attack(3, (3, 4), target="random"),
    "TearAsunder": Attack((5, 7), 1, "hp_loss_count"),
    "Thrash": Attack((4, 6), 2, "consume_attack"),
    "Thunderclap": Attack((4, 7), target="all"),
    "TwinStrike": Attack((5, 7), 2),
    "Unrelenting": Attack((14, 20)),
    "Uppercut": Attack(13),
    "Whirlwind": Attack((5, 8), 0, "energy_x", target="all"),
}


class PrintedAttacks(nn.Module):
    # Hand upgrade flag, turn snapshot prefix plus hand flag, action upgrade flag.
    columns = {"hand": 2, "turn_hand": TIME + 1 + 2, "action": 10}

    def __init__(self, encoder, width):
        super().__init__()
        table = torch.zeros(encoder.vocab_sizes["card"], 2, 7 + len(RULES))
        for kind, attack in ATTACKS.items():
            index = encoder.combat.protocol.card_to_idx[kind]
            table[index] = torch.tensor([attack.features(u) for u in (0, 1)])
        self.register_buffer("table", table)
        # Zero residual keeps the inherited policy unchanged until the first update.
        self.weight = nn.Parameter(torch.zeros(width, table.size(-1)))

    def forward(self, name, group):
        upgraded = group.features[..., self.columns[name]].long()
        features = self.table[group.ids[0], upgraded]
        if name == "action":
            features = features * group.features[..., :1]  # combat play only
        return nn.functional.linear(features, self.weight)
