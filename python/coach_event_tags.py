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


# Dynamic and indirect constructors. Match whole keys so an unfamiliar page
# cannot silently inherit another page's effects just because the suffix matches.
DOLLS = {"DaughterOfTheWind": "Daughter of the Wind", "MrStruggles": "Mr. Struggles", "BingBong": "Bing Bong"}
DYNAMIC = {title: "TAKE" for title in DOLLS.values()}


def _page(event, page, leaves, tag=None):
    for leaf in leaves.split():
        DYNAMIC[f"{event}.pages.{page}.options.{leaf}"] = tag or leaf


_page("RELIC_TRADER", "INITIAL", "TOP MIDDLE BOTTOM", "TRADE")
_page("WAR_HISTORIAN_REPY", "INITIAL", "UNLOCK_CAGE UNLOCK_CHEST")
_page("THE_FUTURE_OF_POTIONS", "INITIAL", "POTION")
_page("SELF_HELP_BOOK", "INITIAL", "READ_THE_BACK READ_PASSAGE READ_ENTIRE_BOOK")
_page("ZEN_WEAVER", "INITIAL", "EMOTIONAL_AWARENESS ARACHNID_ACUPUNCTURE")
_page("WELCOME_TO_WONGOS", "INITIAL", "BARGAIN_BIN FEATURED_ITEM MYSTERY_BOX")
_page("COLORFUL_PHILOSOPHERS", "INITIAL", "IRONCLAD SILENT DEFECT NECROBINDER REGENT", "OFFER_REWARDS")
_page("FAKE_MERCHANT", "INITIAL", "LEAVE FOUL_POTION")
_page("FAKE_MERCHANT", "INITIAL", "FAKE_ANCHOR FAKE_BLOOD_VIAL FAKE_HAPPY_FLOWER FAKE_LEES_WAFFLE "
      "FAKE_MANGO FAKE_ORICHALCUM FAKE_SNECKO_EYE FAKE_STRIKE_DUMMY FAKE_VENERABLE_TEA_SET", "BUY")
_page("TINKER_TIME", "CHOOSE_RIDER", "SAPPING VIOLENCE CHOKING ENERGIZED WISDOM CHAOS EXPERTISE CURIOUS IMPROVEMENT")
_page("ENDLESS_CONVEYOR", "ALL", "CAVIAR SPICY_SNAPPY JELLY_LIVER FRIED_EEL SUSPICIOUS_CONDIMENT "
      "CLAM_ROLL GOLDEN_FYSH SEAPUNK_SALAD", "GRAB")
_page("TRIAL", "INITIAL", "ACCEPT REJECT")
_page("TRIAL", "REJECT", "ACCEPT DOUBLE_DOWN")
for case in ("NOBLE", "MERCHANT", "NONDESCRIPT"):
    for verdict in ("GUILTY", "INNOCENT"):
        _page("TRIAL", case, verdict, f"{case}_{verdict}")
for n in range(1, 5):
    _page("TABLET_OF_TRUTH", f"DECIPHER_{n}", "DECIPHER")
for n, page in enumerate(("INITIAL", "REACH_DEEPER_1"), start=1):
    for tag in ("EXTRACT_CURRENT_PRIZE", "REACH_DEEPER"):
        _page("COLOSSAL_FLOWER", page, f"{tag}_{n}", tag)
_page("SLIPPERY_BRIDGE", "INITIAL", "OVERCOME")
for n in range(8):
    _page("SLIPPERY_BRIDGE", f"HOLD_ON_{n if n < 7 else 'LOOP'}",
          f"HOLD_ON_{n + 1 if n < 6 else 'LOOP'}", "HOLD_ON")
for tool in ("BIG", "SMALL"):
    DYNAMIC["CRYSTAL_SPHERE.minigame." + tool] = tool


def visible_tag(key, event, *, second=False):
    if event == "RelicTrader" and key == "PROCEED":
        return "DONE"
    tag = TAGS.get(key, DYNAMIC.get(key, ""))
    if event == "WarHistorianRepy" and second and tag in ("UNLOCK_CAGE", "UNLOCK_CHEST"):
        return "SECOND_" + tag
    return tag
