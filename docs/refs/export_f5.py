"""Export private F5 references for the Chinese atlas, keyed by simulator ID."""
import argparse
import json
from pathlib import Path
import re

from export import HERE, Pack, export


def describe(code, raw, lang):
    if lang != "zh":
        return ""
    # Base card outside combat. Do not evaluate arbitrary game expressions.
    text = re.sub(r"\{InCombat:(?:[^{}]|\{[^{}]*\})*\|\}", "", raw)
    text = re.sub(r"\{IfUpgraded:show:([^{}]*)\}", lambda m: m[1].partition("|")[2], text)
    text = re.sub(r"\[/?(?:gold|blue|green|red|purple)\]", "", text)
    text = text.replace("{Cards:plural:牌|牌}", "牌").replace("{energyPrefix:energyIcons(1)}", "点能量")
    if code == "ART_OF_WAR":
        text = text.replace("1点{Energy:energyIcons()}", "{Energy:energyIcons()}")
    if code == "ROYAL_STAMP":
        text = text.replace("{Enchantment}", "王室认证（固有、保留）")
    for key, value in VALUES.get(code, {}).items():
        text = re.sub(r"\{" + key + r"(?::diff\(\)|:percentMore\(\))?\}", str(value), text)
        text = text.replace("{" + key + ":energyIcons()}", f"{value}点能量")
    if not text or re.search(r"[{}\[\]]", text):
        raise ValueError(f"Check unresolved effect for {code}: {text}")
    return text


VALUES = json.loads((HERE / "f5_values.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--out", type=Path, default=Path("target/f5_atlas"))
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    data = json.loads((args.out / "contexts.json").read_text())
    cards = [data["cards"][i] for i in data["pickable"]]
    catalog = [(item["kind"], kind, item["id"]) for kind, items in
               (("card", cards), ("relic", data["relics"])) for item in items]
    with args.pack.open("rb") as stream:
        records = export(Pack(stream), not args.text_only, catalog=catalog, describe=describe)
    for key, kind, _ in catalog:
        records[key]["kind"] = kind
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    (args.out / "f5-local.js").write_text(f"window.STSLocal={payload};\n")
    print(len(records), "references,", sum("image" in r for r in records.values()), "images")


if __name__ == "__main__":
    main()
