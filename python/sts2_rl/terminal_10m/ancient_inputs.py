"""v6 pickup facts from sts2-core/content/{ancients,relics}. No RNG or future state."""
import hashlib
from pathlib import Path

from .event_inputs import ROLES, SCALES
from .observation import RunEncoder
from .visible_v5 import EXTRA

BASIC_STRIKES = {"Strike" + c for c in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")}
BASIC_DEFENDS = {"Defend" + c for c in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")}

# Counts are the advertised amounts or selection limits, before skips and modifiers.
# "cards" excludes curses. Never put a random roll in an identity slot.
OFFERS = {
    # Neow
    "ArcaneScroll": dict(cards=1),
    "CursedPearl": dict(gold=333, curse=1, get_card="Greed"),
    "DowsingRod": dict(cards=1, get_card="Dowsing"),
    "GoldenPearl": dict(gold=150),
    "HeftyTablet": dict(cards=1, choices=3, curse=1, get_card="Injury"),
    "Kaleidoscope": dict(card_rewards=2),
    "LargeCapsule": dict(relics=2, cards=2),
    "LeadPaperweight": dict(cards=1, choices=2),
    "LeafyPoultice": dict(max_loss=12, transform=2),
    "LostCoffer": dict(card_rewards=1, potions=1),
    "NeowsBones": dict(relics=2, curse=1),
    "NeowsSacrifice": dict(potions=1, get_potion="Ambergris", curse=1, get_card="Guilty"),
    "NeowsTalisman": dict(upgrade=2),
    "NeowsTorment": dict(cards=1, get_card="NeowsFury"),
    "NewLeaf": dict(transform=1),
    "NutritiousOyster": dict(max_gain=11),
    "PhialHolster": dict(potion_slots=1, potions=2),
    "Pomander": dict(upgrade=1),
    "PrecariousShears": dict(remove=2, damage=16),
    "PreciseScissors": dict(remove=1),
    "ScrollBoxes": dict(choices=2, cards=3),
    "SilkenTress": {},  # current gold
    "SmallCapsule": dict(relics=1),
    # Darv
    "Astrolabe": dict(transform=3, upgrade=3),
    "CallingBell": dict(curse=1, get_card="CurseOfTheBell", relics=3),
    "DustyTome": dict(cards=1, upgrade=1),
    "EmptyCage": dict(remove=2),
    "PandorasBox": {},  # current starter attacks and defenses
    # Nonupeipe
    "BeautifulBracelet": dict(enchant=4),
    "JewelryBox": dict(cards=1, get_card="Apotheosis"),
    "LoomingFruit": dict(max_gain=31),
    "SignetRing": dict(gold=888),
    # Orobas
    "AlchemicalCoffer": dict(potion_slots=4, potions=4),
    "ArchaicTooth": dict(transform=1),
    "ElectricShrymp": dict(enchant=1, skill=1),
    "GlassEye": dict(card_rewards=5),
    "SandCastle": dict(upgrade=6),
    "SeaGlass": dict(choices=15),
    "TouchOfOrobas": {},
    # Pael
    "PaelsClaw": {},
    "PaelsGrowth": dict(enchant=1),
    "PaelsHorn": dict(cards=2, get_card="Relax"),
    "PaelsTooth": dict(remove=5),
    # Tanx
    "Claws": dict(transform=6, get_card="Maul"),
    "TanxsWhistle": dict(cards=1, get_card="Whistle"),
    "TriBoomerang": dict(enchant=3),
    # Tezcatara
    "BiiigHug": dict(remove=4),
    "NutritiousSoup": {},
    "Storybook": dict(cards=1, get_card="BrightestFlame"),
    "ToyBox": dict(relics=5),
    "YummyCookie": dict(upgrade=4),
    # Vakuu
    "BloodSoakedRose": dict(curse=1, get_card="Enthralled"),
    "DistinguishedCape": dict(curse=2, cards=3, get_card="Apparition"),
    "PreservedFog": dict(remove=3, curse=1, get_card="Folly"),
    "SereTalon": dict(max_loss=9, cards=3, get_card="Wish"),
}

# Explicit inventory: ongoing effects stay on the original relic token.
PASSIVE = frozenset("""
BoomingConch FishingRod LavaRock SilverCrucible StoneHumidifier WingedBoots
BlackStar Ectoplasm PhilosophersStone RunicPyramid SneckoEye Sozu VelvetChoker
BlessedAntler BrilliantScarf DelicateFrond DiamondDiadem FurCoat Glitter
Driftwood PrismaticGem RadiantPearl
PaelsBlood PaelsEye PaelsFlesh PaelsLegion PaelsTears PaelsWing
Crossbow IronClub MeatCleaver Sai SpikedGauntlets ThrowingAxe WarHammer
GoldenCompass PumpkinCandle SealOfGold ToastyMittens VeryHotCocoa
ChoicesParadox Fiddle JeweledMask LordsParasol MusicBox WhisperingEarring
""".split())

# Ironclad A0. These are deterministic exchanges visible in the current deck/belt.
def resolve(kind, state):
    if kind in PASSIVE:
        return {}
    if kind not in OFFERS:
        raise ValueError(f"unmapped ancient relic {kind}")
    fields = OFFERS[kind].copy()
    if kind == "SilkenTress":
        if type(state["gold"]) is not int or state["gold"] < 0:
            raise ValueError("invalid SilkenTress gold")
        fields["pay"] = state["gold"]
    elif kind in ("PandorasBox", "PaelsClaw", "NutritiousSoup"):
        if kind == "PandorasBox":
            fields["transform"] = sum(
                c["kind"] in BASIC_STRIKES | BASIC_DEFENDS
                and (not c["enchant"] or c["enchant"][0] != "TezcatarasEmber")
                for c in state["deck"])
        else:
            targets = BASIC_STRIKES if kind == "NutritiousSoup" else BASIC_DEFENDS | {"UltimateDefend"}
            fields["enchant"] = sum(c["kind"] in targets and not c["enchant"] for c in state["deck"])
    elif kind == "ArchaicTooth":
        upgrades = {"Bash": "Break", "Neutralize": "Suppress", "Unleash": "Protector",
                    "FallingStar": "MeteorShower", "Dualcast": "Quadcast"}
        original = next((c["kind"] for c in state["deck"] if c["kind"] in upgrades), None)
        if not original:
            raise ValueError("ArchaicTooth without a transformable starter")
        fields.update(give_card=original, get_card=upgrades[original])
    elif kind == "TouchOfOrobas":
        starters = {"BurningBlood": "BlackBlood", "BlackBlood": "Circlet"}
        starter = next((r["kind"] for r in state["relics"] if r["kind"] in starters), None)
        if not starter:
            raise ValueError("TouchOfOrobas without starter")
        fields.update(give_relic=starter, get_relic=starters[starter])
    return fields


def schema(v6=True):
    files = ("visible_v4.py", "visible_v5.py", "model.py", "identities.py", "inputs.py", "observation.py")
    if v6:
        files += ("ancient_inputs.py", "event_inputs.py")
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in files)).hexdigest()


class AncientEncoder(RunEncoder):
    """Keep the fingerprinted v5 encoder intact. Reuse its event slots on ancient rows."""
    def __init__(self, *, guard=None):
        super().__init__(f6=True, event_offers=True, v5=True, guard=guard)
        self.inputs.version = 6
        width, ids = self.snapshot_groups["action"]
        self.scalar_start = width - len(SCALES)
        self.role_start = len(ids) - 2 - len(ROLES)
        if ids[self.role_start:-2] != tuple(ROLES.values()):
            raise ValueError("event role layout changed")
        if OFFERS.keys() & PASSIVE:
            raise ValueError("conflicting ancient effects")
        for kind in OFFERS.keys() | PASSIVE:
            if self.combat.protocol.relic_to_idx.get(kind, 0) < 2:
                raise ValueError(f"unknown ancient relic {kind}")
            self.fields(OFFERS.get(kind, {}))

    def fields(self, offer):
        extra = offer.keys() - ROLES.keys() - SCALES.keys() - {"card_rewards", "potion_slots"}
        if extra:
            raise ValueError(f"unknown ancient fields {extra}")
        roles = []
        for role, table in self.inputs.role_tables.items():
            if role in offer and table.get(offer[role], 0) < 2:
                raise ValueError(f"unknown {role} {offer[role]}")
            roles.append(table[offer[role]] if role in offer else 0)
        return [offer.get(k, 0) / scale for k, scale in SCALES.items()], roles

    def encode(self, state):
        obs = super().encode(state)
        if state["phase"] != "ancient":
            return obs
        token = obs["action"]
        for i, action in enumerate(state["actions"]):
            if action["type"] != "ancient_option":
                continue
            try:
                offer = resolve(action["relic_kind"], state)
                values, roles = self.fields(offer)
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                if self.guard is None:
                    raise
                self.guard.report(state, [f"ancient offer: {exc}"])
                continue
            token.features[i, self.scalar_start:self.scalar_start + len(values)] = values
            for j, value in enumerate(roles, self.role_start):
                token.ids[j][i] = value
            # v5 action extension 56:58 is unused for ancient_option. Distinguish
            # additional belt capacity from potions and reward screens from cards.
            start = token.features.shape[1] - EXTRA["action"] + 56
            token.features[i, start:start + 2] = offer.get("potion_slots", 0) / 4, offer.get("card_rewards", 0) / 5
        return obs
