"""Frozen append-only additions to 7E. Verify against a built sts2-core registry."""
import json
from pathlib import Path
import re

from ..protocol import CONTRACTS_DIR

PATH = CONTRACTS_DIR / "terminal_inputs_v2.json"


def registry(directory):
    result = {}
    for key in ("cards", "potions", "relics", "powers", "monsters", "events"):
        source = (directory / f"{key}.rs").read_text()
        if key == "monsters":
            names = re.findall(r'Self::\w+(?:\(_\))? => "([A-Z0-9_]+)"', source)
        else:
            body = source.split("pub enum ", 1)[1].split("\n}", 1)[0]
            names = re.findall(r"^    (\w+)", body, re.M)
        if not names or len(names) != len(set(names)):
            raise ValueError(f"invalid {key} registry")
        result[key] = set(names)
    return result


def audit(directory):
    from .identities import MONSTERS
    base = json.loads((CONTRACTS_DIR / "stage7e_protocol.json").read_text())["vocab"]
    base.update(monsters=MONSTERS, events=[])
    extra = json.loads(PATH.read_text())
    for key, names in registry(directory).items():
        old = set(base[key])
        added = extra.get(key, [])
        assert not old.intersection(added) and len(set(added)) == len(added)
        missing = names - old - set(added)
        print(key, len(names), "legacy gaps", len(names - old), "remaining", sorted(missing))
        if missing:
            raise ValueError("append missing names without reordering existing indices")


if __name__ == "__main__":
    import sys
    audit(Path(sys.argv[1]))
