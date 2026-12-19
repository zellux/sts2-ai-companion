"""Export a private, versioned Ironclad text catalog. No combat previews or artwork."""
import argparse
import gzip
import json
from pathlib import Path
import re
import subprocess

from export import Pack

ROOT = Path(__file__).resolve().parents[2]


def catalog(pack, cards, version):
    tables = {lang: json.loads(pack.read(f"localization/{lang}/cards.json"))
              for lang in ("eng", "zhs")}
    records = {}
    for card in cards:
        key = card["id"]
        text = {lang: {field: table[f"{key}.{field}"] for field in ("title", "description")}
                for lang, table in tables.items()}
        # Names include formatting conditionals such as InCombat, not just numeric variables.
        placeholders = sorted({name for t in text.values()
                               for name in re.findall(r"\{([A-Za-z_][A-Za-z_0-9]*)(?=[:}])", t["description"])})
        if key in records:
            raise ValueError(f"Duplicate card ID {key}")
        records[key] = dict(text=text, placeholders=placeholders,
                            simulator={k: v for k, v in card.items() if k != "id"})
    return dict(schema=1, game_version=version, cards=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--bridge", type=Path, default=ROOT / "target/release/combat-bridge")
    parser.add_argument("--out", type=Path, default=ROOT / "target/card_inputs")
    args = parser.parse_args()
    version = json.loads(args.pack.with_name("release_info.json").read_text())["version"]
    response = subprocess.check_output([str(args.bridge)], input=b'{"op":"list_catalog"}\n')
    cards = json.loads(response)["ironclad_cards"]
    with args.pack.open("rb") as stream:
        result = catalog(Pack(stream), cards, version)
    raw = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
    compressed = gzip.compress(raw, mtime=0)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ironclad.json").write_bytes(raw)
    (args.out / "ironclad.json.gz").write_bytes(compressed)
    print(f"{version}, {len(cards)} cards, {len(raw)} bytes JSON, {len(compressed)} bytes gzip")


if __name__ == "__main__":
    main()
