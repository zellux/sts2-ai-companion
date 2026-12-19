"""Compile the local English card templates to numeric, board-independent inputs."""
import argparse
import json
from pathlib import Path
import re

from .printed_attacks import ATTACKS, BLOCKS, BLOCK_FLAGS, RULES, Attack

# The first 32 columns retain the printed-attacks layout.
FIELDS = ("attack", "damage", "hits", "hits_if_true", "damage_scale", "all", "random",
          *RULES, "block", "block_per_strength", "retaliation", "damage_on_gain",
          *BLOCK_FLAGS, "cost_x", "play_count_x", "play_count_base", "block_times_if_true")
SCALES = dict(damage=20, hits=3, hits_if_true=3, damage_scale=10, block=20,
              block_per_strength=10, retaliation=10, damage_on_gain=10, block_times_if_true=3)


def compile_row(meta, text, upgraded):
    """Resolve printed constants from the reviewed simulator definitions, never previews."""
    kind = meta["kind"]
    text = re.sub(r"\[/?gold\]", "", text.split("{InCombat:")[0])
    row = dict.fromkeys(FIELDS, 0)
    def value(pair):
        return pair[int(upgraded)] if isinstance(pair, tuple) else pair

    attack = ATTACKS.get(kind)
    if kind == "Break":
        attack = Attack((20, 30))
    if meta["card_type"] == "Attack":
        if not attack or "damage" not in text:
            raise ValueError(f"Unmapped attack: {kind}")
        row.update(attack=1, damage=value(attack.damage), damage_scale=value(attack.scaling),
                   all=int("ALL enemies" in text), random=int("random enemy" in text))
        if attack.rule:
            row[attack.rule] = 1
        hits, conditional = 1, 0
        if "X times" in text:
            hits = 0
            row["energy_x"] = 1
        elif "damage for each card Exhausted" in text:
            hits = 0
            row["cards_exhausted"] = 1
        elif "hits twice" in text and "If the enemy is Vulnerable" in text:
            conditional = 2
        elif "hits {Repeat:diff()}" in text and "If you lost HP this turn" in text:
            conditional = value(attack.conditional_hits)
        elif "{Repeat:diff()}" in text:
            hits = value(attack.hits)
        elif "damage twice" in text:
            hits = 2
        if (hits, conditional) != (value(attack.hits), value(attack.conditional_hits)):
            raise ValueError(f"Check repeat wording for {kind}")
        row.update(hits=hits, hits_if_true=conditional)
    block = BLOCKS.get(kind)
    if block:
        row.update(block=value(block.amount), block_per_strength=value(block.strength),
                   retaliation=value(block.retaliation), damage_on_gain=value(block.damage_on_gain))
        for flag in block.flags:
            row[flag] = 1
        if "Gain another {Block:diff()} Block" in text:
            row["block_times_if_true"] = 2
        if bool(row["block_times_if_true"]) != bool(row["twice_if_exhausted"]):
            raise ValueError(f"Check block wording for {kind}")
    elif "{Block:diff()}" in text or "{CalculatedBlock:" in text:
        raise ValueError(f"Unmapped block: {kind}")
    row["cost_x"] = int(meta["is_x_cost"])
    if "Play the top X" in text:
        row["play_count_x"] = 1
        row["play_count_base"] = int(upgraded and "X{IfUpgraded:show:+1}" in text)
    if bool(row["cost_x"]) != bool(row["energy_x"] or row["play_count_x"]):
        raise ValueError(f"Check X dependency for {kind}")
    return [row[k] for k in FIELDS]


def compile_catalog(source):
    if source["schema"] != 1 or source["game_version"] != "v0.111.1":
        raise ValueError("Review printed values for this game version first")
    cards = {}
    for card in source["cards"].values():
        meta = card["simulator"]
        kind = meta["kind"]
        if kind in cards:
            raise ValueError(f"Duplicate card kind {kind}")
        cards[kind] = [compile_row(meta, card["text"]["eng"]["description"], u) for u in (0, 1)]
    missing = (ATTACKS.keys() | BLOCKS.keys() | {"Break", "Cascade"}) - cards.keys()
    if missing:
        raise ValueError(f"Missing card definitions: {sorted(missing)}")
    return dict(schema=1, game_version=source["game_version"], fields=FIELDS,
                divisors=[SCALES.get(k, 1) for k in FIELDS], cards=cards)


def install_table(model, encoder, data):
    import torch
    if (data["schema"] != 1 or data["game_version"] != "v0.111.1" or tuple(data["fields"]) != FIELDS
            or data["divisors"] != [SCALES.get(k, 1) for k in FIELDS]):
        raise ValueError("Incompatible card input format")
    table = torch.zeros_like(model.printed.table, device="cpu")
    divisors = torch.tensor(data["divisors"])
    for kind, pair in data["cards"].items():
        values = torch.tensor(pair, dtype=torch.float32)
        if values.shape != (2, len(FIELDS)) or not torch.isfinite(values).all():
            raise ValueError(f"Invalid card input for {kind}")
        table[encoder.combat.protocol.card_to_idx[kind]] = values / divisors
    model.printed.table.copy_(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compile_catalog(json.loads(args.source.read_text()))
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(len(result["cards"]), "cards,", len(FIELDS), "columns")
