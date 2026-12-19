"""Static damage and block clauses for starter and draftable Ironclad cards.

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


BLOCK_FLAGS = ("direct", "twice_if_exhausted", "per_non_attack_exhausted",
               "per_attack_this_turn", "per_exhaust", "turn_start", "plating",
               "retain", "double_first", "halve_from_vulnerable")


@dataclass(frozen=True)
class Block:
    amount: Value
    flags: tuple[str, ...] = ("direct",)
    strength: Value = 0
    retaliation: Value = 0
    damage_on_gain: Value = 0

    def features(self, upgraded):
        def select(v):
            return v[upgraded] if isinstance(v, tuple) else v
        return (select(self.amount) / 20, select(self.strength) / 10,
                select(self.retaliation) / 10, select(self.damage_on_gain) / 10,
                *(float(flag in self.flags) for flag in BLOCK_FLAGS))


BLOCKS = {
    "DefendIronclad": Block((5, 8)),
    "Armaments": Block(5),
    "Barricade": Block(0, ("retain",)),
    "BloodWall": Block((16, 20)),
    "Colossus": Block((4, 7), ("direct", "halve_from_vulnerable")),
    "CrimsonMantle": Block((7, 10), ("turn_start",)),
    "EvilEye": Block((8, 11), ("direct", "twice_if_exhausted")),
    "ExpectAFight": Block((15, 16), strength=(5, 8)),
    "FeelNoPain": Block((3, 4), ("per_exhaust",)),
    "FlameBarrier": Block((12, 16), retaliation=(4, 6)),
    "Impervious": Block((30, 40)),
    "IronWave": Block((5, 7)),
    "Juggernaut": Block(0, (), damage_on_gain=(6, 8)),
    "Rage": Block((3, 5), ("per_attack_this_turn",)),
    "SecondWind": Block((5, 7), ("per_non_attack_exhausted",)),
    "ShrugItOff": Block((8, 11)),
    "StoneArmor": Block((4, 6), ("plating",)),
    "Taunt": Block((6, 7)),
    "TrueGrit": Block((7, 9)),
    "Unmovable": Block(0, ("double_first",)),
}

ATTACK_WIDTH = 7 + len(RULES)
BLOCK_WIDTH = 4 + len(BLOCK_FLAGS)


class PrintedAttacks(nn.Module):
    # Hand upgrade flag, turn snapshot prefix plus hand flag, action upgrade flag.
    columns = {"hand": 2, "turn_hand": TIME + 1 + 2, "action": 10}

    def __init__(self, encoder, width, *, numeric_width=None):
        super().__init__()
        table = torch.zeros(encoder.vocab_sizes["card"], 2, numeric_width or ATTACK_WIDTH + BLOCK_WIDTH)
        for catalog, cols in ((ATTACKS, slice(None, ATTACK_WIDTH)), (BLOCKS, slice(ATTACK_WIDTH, ATTACK_WIDTH + BLOCK_WIDTH))):
            for kind, clause in catalog.items():
                index = encoder.combat.protocol.card_to_idx[kind]
                table[index, :, cols] = torch.tensor([clause.features(u) for u in (0, 1)])
        self.macro_upgrade = None
        if encoder.f8:
            from ..stage4.protocol import (MACRO_ACTION_TYPES, MAP_POINT_TYPES, REST_KINDS,
                                           REWARD_KINDS, SELECT_PURPOSES)
            self.macro_upgrade = encoder.combat.action_feat_dim + 1 + sum(map(len, (
                MACRO_ACTION_TYPES, MAP_POINT_TYPES, REST_KINDS, REWARD_KINDS, SELECT_PURPOSES,
                encoder.combat.protocol.card_type_to_idx)))
        self.register_buffer("table", table)
        # Zero residual keeps the inherited policy unchanged until the first update.
        self.weight = nn.Parameter(torch.zeros(width, table.size(-1)))

    def forward(self, name, group):
        upgraded = group.features[..., self.columns[name]].long()
        if name == "action" and self.macro_upgrade is not None:
            upgraded = upgraded + group.features[..., self.macro_upgrade].long()
        features = self.table[group.ids[0], upgraded]
        if name == "action" and self.macro_upgrade is None:
            features = features * group.features[..., :1]  # combat play only
        return nn.functional.linear(features, self.weight)
