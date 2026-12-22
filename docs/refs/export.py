"""Build a private, offline STS2 reference overlay from a Godot v3 pack."""
import argparse
import base64
import io
import json
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home() / ("Library/Application Support/Steam/steamapps/common/"
                         "Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/Slay the Spire 2.pck")
TABLES = {"card": "cards", "relic": "relics", "boss": "monsters", "potion": "potions"}
# Base values from the handbook. Never guess unknown runtime substitutions.
VALUES = {
    "BASH": {"Damage": 8, "VulnerablePower": 2},
    "STRIKE_IRONCLAD": {"Damage": 6},
    "DEFEND_IRONCLAD": {"Block": 5},
    "ANGER": {"Damage": 6},
    "FLAME_BARRIER": {"Block": 12, "DamageBack": 4},
    "SHRUG_IT_OFF": {"Block": 8, "Cards": 1},
    "BURNING_BLOOD": {"Heal": 6},
    "AKABEKO": {"VigorPower": 8},
    "HORN_CLEAT": {"Block": 14},
}


class Pack:
    def __init__(self, stream):
        self.stream = stream
        if stream.read(8) != b"GDPC\x03\0\0\0":
            raise ValueError("Expected Godot PCK format 3")
        stream.seek(20)
        flags, base, directory = struct.unpack("<IQQ", stream.read(20))
        if flags & 1:
            raise ValueError("Encrypted directories are unsupported")
        stream.seek(directory)
        self.files = {}
        for _ in range(self.number()):
            name = stream.read(self.number()).rstrip(b"\0").decode()
            offset, length, flags = struct.unpack("<QQ16xI", stream.read(36))
            if not flags & 1:
                self.files[name] = (base + offset, length)

    def number(self):
        return struct.unpack("<I", self.stream.read(4))[0]

    def read(self, key):
        offset, length = self.files[key]
        self.stream.seek(offset)
        return self.stream.read(length)


def thumbnail(data):
    from PIL import Image
    if data[:4] != b"GST2":
        return None
    encoding, w, h, _, fmt = struct.unpack_from("<IHHII", data, 36)
    if encoding in (1, 2):
        image = Image.open(io.BytesIO(data[56:]))
    elif encoding == 0 and fmt == 19:  # Godot FORMAT_DXT5
        image = Image.frombytes("RGBA", (w, h), data[52:], "bcn", (3, "DXT5"))
    elif encoding == 0 and fmt == 22:
        image = Image.frombytes("RGBA", (w, h), data[52:], "bcn", (7, "BC7"))
    else:
        return None
    image.thumbnail((240, 156), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "WEBP", quality=84)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()


def effect(code, text):
    for key, value in VALUES.get(code, {}).items():
        text = text.replace("{" + key + ":diff()}", str(value)).replace("{" + key + "}", str(value))
    text = re.sub(r"\[/?(gold|green|blue|red)\]", "", text)
    return text if not re.search(r"[{}\[\]]", text) else ""


def export(pack, images, *, catalog=None, describe=None):
    if catalog is None:
        pairs = json.loads(subprocess.check_output(
            ["node", "-p", 'JSON.stringify(require("./refs.js"))'], cwd=HERE))
        catalog = [(key, kind, None) for key, kind in pairs]
    tables = {(kind, lang): json.loads(pack.read(f"localization/{locale}/{table}.json"))
              for kind, table in TABLES.items() for lang, locale in [("zh", "zhs"), ("en", "eng")]}
    portraits = {Path(k).name.split(".")[0]: k for k in sorted(pack.files, key=lambda path: "/beta/" not in path)
                 if k.startswith(("images/packed/card_portraits/", "images/relics/", "images/potions/"))
                 and k.endswith(".png.import")}
    result = {}
    for key, kind, exact_id in catalog:
        if kind not in TABLES:
            continue
        code = re.sub(r"([a-z])([A-Z])", r"\1_\2", key.rstrip("+")).replace(" ", "_").upper()
        code = exact_id or re.sub("_(BOSS|NORMAL|ELITE)$", "", code)
        record = {}
        for lang in ("zh", "en"):
            table = tables[kind, lang]
            name = table.get(code + (".name" if kind == "boss" else ".title"))
            if not name or "{" in name:
                break
            info = {"name": name + ("+" if key.endswith("+") else "")}
            if kind == "boss":
                info["moves"] = [v for k, v in table.items()
                                 if k.startswith(code + ".moves.") and k.endswith(".title")]
            elif not key.endswith("+"):
                raw = table.get(code + ".description", "")
                description = describe(code, raw, lang) if describe else effect(code, raw)
                if description:
                    info["effect"] = description
            record[lang] = info
        if len(record) != 2:
            continue
        source = portraits.get(code.lower()) or portraits.get(code.lower() + "_ironclad")
        if images and source and kind != "boss":
            path = re.search(rb'path(?:\.(?:bptc|s3tc))?="res://([^"]+)"', pack.read(source))
            if path and path[1].decode() in pack.files:
                image = thumbnail(pack.read(path[1].decode()))
                if image:
                    record["image"] = image
        result[key] = record
    if not result:
        raise ValueError("No matching references found")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--text-only", action="store_true", help="Skip images and Pillow")
    args = parser.parse_args()
    with args.pack.open("rb") as stream:
        records = export(Pack(stream), not args.text_only)
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    (HERE / "local.js").write_text(f"window.STSLocal={payload};\n", encoding="utf-8")
    print(len(records), "references,", sum("image" in r for r in records.values()), "images")
