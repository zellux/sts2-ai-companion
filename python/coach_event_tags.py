"""Regenerate the live option lookup from literal Spireborn event constructors."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contracts/coach_event_tags.json"
EVENTS = ROOT / "third_party/spireborn/crates/sts2-core/src/content/events"
LITERAL = re.compile(
    r'EventOption::(?:new|with_arg)\(\s*"([A-Z0-9_]+\.pages\.[A-Z0-9_]+\.options\.[A-Z0-9_]+)"'
    r'\s*,\s*"([A-Z0-9_]+)"\s*[,)]'
)


def generate(directory):
    tags = {}
    for path in sorted(directory.glob("*.rs")):
        for key, tag in LITERAL.findall(path.read_text()):
            if tags.setdefault(key, tag) != tag:
                raise ValueError(f"Ambiguous simulator option {key}")
    if not tags:
        raise ValueError(f"No simulator options found in {directory}")
    return tags


if __name__ == "__main__":
    CONTRACT.write_text(json.dumps(generate(EVENTS), sort_keys=True, indent=2) + "\n")
else:
    TAGS = json.loads(CONTRACT.read_text())

    def event_tag(key):
        # Dynamic keys from relic_trader.rs and tablet_of_truth.rs.
        if re.fullmatch(r"RELIC_TRADER\.pages\.INITIAL\.options\.(TOP|MIDDLE|BOTTOM)", key):
            return "TRADE"
        if re.fullmatch(r"TABLET_OF_TRUTH\.pages\.DECIPHER_[0-9]+\.options\.DECIPHER", key):
            return "DECIPHER"
        return TAGS.get(key, "")
