"""Compile local display templates and simulator variables without combat state."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from export import Pack, HERE

ROOT = HERE.parents[1]
TRIGGERS = {
    "combat_start": r"start (?:of )?(?:each |every |the )?combat|begin each combat",
    "combat_end": r"end of (?:each )?combat|after (?:each )?combat",
    "turn_start": r"start of (?:each |your )?turn|beginning of your turn",
    "turn_end": r"end of (?:each |your )?turn",
    "play_attack": r"play .*?attacks?|attack you play",
    "play_skill": r"play .*?skills?|skill you play",
    "play_power": r"play .*?powers?|power you play",
    "play_card": r"play .*?cards?|card you play",
    "per_turn": r"single turn|each turn|every turn|this turn",
    "hp_loss": r"lose .*?hp|take .*?damage",
    "pickup": r"(?:upon|on) pickup|when you obtain",
    "shuffle": r"shuffle", "exhaust": r"exhaust", "potion": r"potion",
    "rest": r"rest", "shop": r"merchant|shop", "elite": r"elite", "boss": r"boss",
    "first": r"first", "next": r"next", "draw": r"draw ", "double": r"double",
    "all_enemies": r"all enemies", "random": r"random", "conditional": r"\bif\b",
    "repeat": r"every|whenever", "energy": r"energy", "attack": r"attack",
    "cost_x": r"cost x", "reward": r"card reward", "transform": r"transform",
    "orb": r"orb", "ethereal": r"ethereal", "no_effect": r"does nothing|circlet",
    "reroll": r"reroll", "colorless": r"colorless", "encounter": r"encounter",
    "enchant": r"enchant", "block": r"block", "heal": r"heal", "damage": r"damage", "gold": r"gold",
}
# Retain the original names so a threshold (Cards) is distinct from a draw effect.
VARIABLES = ("Cards Energy Block Heal Damage MaxHp StrengthPower Gold DexterityPower Turns "
             "Relics Stars ExtraDamage PotionSlots Combats VulnerablePower Potions HpLoss "
             "HpThreshold Discount Repeat VigorPower WeakPower ThornsPower BlockNextTurn "
             "GainEnergy LoseEnergy EnemyStrength SelfStrength DamageTurn PlatingPower Increase").split()


def compile_row(record, description):
    text = re.sub(r"\[/?\w+\]", "", description).lower().replace("\n", " ")
    values = record["vars"]
    words = re.sub(r"\{[^{}]*\}", "N", text)
    row = [int(bool(re.search(p, words))) for p in TRIGGERS.values()]
    row += [values.get(k, 0) for k in VARIABLES]
    # Ordinals sometimes appear literally in the template rather than a DynamicVar.
    ordinal = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", text)
    row.append(int(ordinal[1]) if ordinal else 0)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "target/card_inputs")
    args = parser.parse_args()
    version = json.loads(args.pack.with_name("release_info.json").read_text())["version"]
    if version != "v0.111.1":
        raise ValueError("Review relic templates for this version")
    with args.pack.open("rb") as stream:
        pack = Pack(stream)
        texts = {lang: json.loads(pack.read(f"localization/{lang}/relics.json")) for lang in ("eng", "zhs")}
    records = json.loads(subprocess.check_output([ROOT / "target/release/combat-bridge"],
                                                 input=b'{"op":"relic_catalog"}\n'))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "relic_text.json").write_text(json.dumps(texts, ensure_ascii=False))
    rows = {r["kind"]: compile_row(r, texts["eng"][r["id"] + ".description"]) for r in records}
    fields = [*TRIGGERS, *VARIABLES, "ordinal"]
    out = dict(schema=1, game_version=version, fields=fields, relics=rows)
    (args.out / "relics.json").write_text(json.dumps(out, separators=(",", ":")))
    print(len(rows), len(fields), sum(any(x) for x in rows.values()), "with recognized features")
    for name in ("OrnamentalFan", "Anchor", "BurningBlood", "Vajra", "PenNib", "BagOfPreparation"):
        print(name, {k: v for k, v in zip(fields, rows[name]) if v})


if __name__ == "__main__":
    main()
