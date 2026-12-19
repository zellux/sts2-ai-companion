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


# Keys built at runtime, separate from the literal constructor inventory.
def visible_tag(key, event, *, second=False):
    if key in TAGS:
        return TAGS[key]
    leaf = key.rsplit(".", 1)[-1]
    if event == "DollRoom" and "." not in key:
        return "TAKE"
    if event == "RelicTrader" and key == "PROCEED":
        return "DONE"
    if event == "CrystalSphere" and key in ("CRYSTAL_SPHERE.minigame.BIG", "CRYSTAL_SPHERE.minigame.SMALL"):
        return leaf
    if ".options." not in key:
        return ""
    if event == "WarHistorianRepy" and leaf in ("UNLOCK_CAGE", "UNLOCK_CHEST"):
        return ("SECOND_" if second else "") + leaf
    if event == "Trial":
        if leaf in ("GUILTY", "INNOCENT"):
            return key.split(".")[2] + "_" + leaf
        return leaf
    if event == "SlipperyBridge":
        return "HOLD_ON" if leaf.startswith("HOLD_ON_") else leaf
    if event == "ColossalFlower":
        return re.sub(r"_[12]$", "", leaf)
    if event == "FakeMerchant":
        return "BUY" if leaf.startswith("FAKE_") else leaf
    if event == "ColorfulPhilosophers":
        return "OFFER_REWARDS"
    if event == "EndlessConveyor":
        return "GRAB"
    if event in ("SelfHelpBook", "TinkerTime", "WelcomeToWongos", "ZenWeaver", "TheFutureOfPotions"):
        return leaf
    return event_tag(key)
