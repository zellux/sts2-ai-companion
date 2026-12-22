"""Build the private card and relic overlay for the LAN dashboard."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from export import HERE, Pack, export

ENCHANTMENTS = {"PAELS_CLAW": "GOOPY", "PAELS_GROWTH": "CLONE", "ROYAL_STAMP": "ROYALLY_APPROVED"}


def describe(raw, values, lang):
    # Outside a run, use the unbound alternative of StringValue conditionals.
    text = re.sub(r"\{\w+\.StringValue:cond:(?:[^{}|]|\{[^{}]*\})*\|([^{}]*)\}", r"\1", raw)
    text = re.sub(r"\[/?(?:gold|green|blue|red|purple)\]", "", text)
    zh = lang == "zh"
    text = text.replace("1点{Energy:energyIcons()}", "{Energy:energyIcons()}")
    text = text.replace("{singleStarIcon}", "星星" if zh else "Star")
    text = text.replace("{energyPrefix:energyIcons(1)}", "能量" if zh else "Energy")

    def render(match):
        name, _, fmt = match[1].partition(":")
        value = values[name]
        if fmt.startswith("plural:"):
            return fmt[7:].split("|")[int(value != 1)].replace("{}", str(value))
        if fmt == "energyIcons()":
            return f"{value}点能量" if zh else f"{value} Energy"
        if fmt == "starIcons()":
            return f"{value}颗星星" if zh else f"{value} Star" + ("s" if value != 1 else "")
        if fmt not in ("", "diff()", "percentMore()"):
            raise ValueError(fmt)
        return str(value)

    text = re.sub(r"\{((?:[^{}]|\{\})+)\}", render, text)
    if not text or re.search(r"[{}\[\]]", text):
        raise ValueError(text)
    return text


def build(pack, bridge):
    def query(op):
        return json.loads(subprocess.check_output([bridge], input=json.dumps({"op": op}) + "\n", text=True))

    cards = query("list_catalog")["ironclad_cards"]
    relics = query("relic_catalog")
    records = export(pack, True, catalog=[(c["kind"], "card", c["id"]) for c in cards])
    values = {r["id"]: r["vars"] for r in relics}
    # Initial counters are saved properties. The integer bridge truncates the 1.25 multiplier.
    values["BONE_TEA"]["Combats"] = 1
    values["EMBER_TEA"]["Combats"] = 5
    values["BOWLER_HAT"]["GoldIncrease"] = 25
    names = {lang: json.loads(pack.read(f"localization/{locale}/enchantments.json"))
             for lang, locale in (("zh", "zhs"), ("en", "eng"))}

    def effect(code, raw, lang):
        fields = values[code].copy()
        if code in ENCHANTMENTS:
            title = names[lang][ENCHANTMENTS[code] + ".title"]
            fields.update(EnchantmentName=title, Enchantment=title)
        try:
            return describe(raw, fields, lang)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{code} ({lang}): {exc}") from exc

    items = export(pack, True, catalog=[(r["kind"], "relic", r["id"]) for r in relics], describe=effect)
    for item in items.values():
        item["kind"] = "relic"
    records.update(items)
    missing = [r["kind"] for r in cards + relics if r["kind"] not in records]
    if missing:
        raise ValueError(f"Missing references: {missing}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--bridge", type=Path, default=HERE.parents[1] / "target/release/combat-bridge")
    args = parser.parse_args()
    version = json.loads(args.pack.with_name("release_info.json").read_text())["version"]
    if version != "v0.111.1":
        raise ValueError("Review relic variables for this version")
    with args.pack.open("rb") as stream:
        pack = Pack(stream)
        dashboard = build(pack, args.bridge)
        records = export(pack, True)
        records.update(dashboard)
    print(len(dashboard), "dashboard references. Missing art:", [k for k, v in dashboard.items() if "image" not in v])
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    temp = HERE / "local.js.tmp"
    temp.write_text(f"window.STSLocal={payload};\n", encoding="utf-8")
    temp.replace(HERE / "local.js")
