"""Current option, before the click. Values are displayed offers, not outcomes."""
from math import isfinite

from coach_event_tags import visible_tag

# Values are magnitudes. Keep loss and gain separate, including simultaneous effects.
SCALES = dict(damage=20, heal=40, max_gain=20, max_loss=20, pay=200, gold=200,
              relics=3, potions=3, cards=3, choices=8, remove=3, upgrade=4,
              transform=3, enchant=3, amount=10, hp=150, divinations=6,
              attack=1, skill=1, power=1, all_upgrades=1, curse=1, stage=5, downgrade=4)
ROLES = dict(get_relic="relic", give_relic="relic", give_card="card", get_card="card",
             give_potion="potion", get_potion="potion")

# String numeric values reference a current, visible variable. No random reward IDs.
RULES = {
    "AbyssalBaths": {
        "IMMERSE": dict(max_gain=2, damage="Damage"), "LINGER": dict(max_gain=2, damage="Damage"),
        "ABSTAIN": dict(heal=10), "EXIT_BATHS": {}},
    "Amalgamator": {"COMBINE_STRIKES": dict(remove=2, get_card="UltimateStrike"), "COMBINE_DEFENDS": dict(remove=2, get_card="UltimateDefend")},
    "AromaOfChaos": {"LET_GO": dict(transform=1), "MAINTAIN_CONTROL": dict(upgrade=1)},
    "BattlewornDummy": {"SETTING_1": dict(hp="Setting1Hp", potions=1),
                        "SETTING_2": dict(hp="Setting2Hp", upgrade=2), "SETTING_3": dict(hp="Setting3Hp", relics=1)},
    "BrainLeech": {"RIP": dict(damage=5, choices=3), "SHARE_KNOWLEDGE": dict(cards=1, choices=5)},
    "ByrdonisNest": {"EAT": dict(max_gain=7), "TAKE": dict(get_card="ByrdonisEgg")},
    "ColossalFlower": {"EXTRACT_CURRENT_PRIZE": {}, "REACH_DEEPER": {}, "EXTRACT_INSTEAD": dict(gold=135),
                       "POLLINOUS_CORE": dict(damage=7, get_relic="PollinousCore")},
    "ColorfulPhilosophers": {"OFFER_REWARDS": dict(cards=3, choices=3)},
    "CrystalSphere": {"UNCOVER_FUTURE": dict(pay="UncoverFutureCost", divinations=3),
                      "PAYMENT_PLAN": dict(curse=1, divinations=6), "BIG": {}, "SMALL": {}},
    "DenseVegetation": {"TRUDGE_ON": dict(damage=8, gold="Gold"), "REST": dict(heal="Heal"), "FIGHT": {}},
    "DollRoom": {"RANDOM": dict(relics=1), "TAKE_SOME_TIME": dict(damage=5, choices=2),
                 "EXAMINE": dict(damage=15, choices=3), "TAKE": dict(get_relic="@")},
    "DoorsOfLightAndDark": {"LIGHT": dict(upgrade=2), "DARK": dict(remove=1)},
    "DrowningBeacon": {"BOTTLE": dict(get_potion="GlowwaterPotion"), "CLIMB": dict(max_loss=13, get_relic="FresnelLens")},
    "EndlessConveyor": {"GRAB": dict(pay=40), "OBSERVE_CHEF": dict(upgrade=1), "LEAVE": {}},
    "FakeMerchant": {"BUY": dict(pay="Price", get_relic="@"), "FOUL_POTION": dict(give_potion="FoulPotion"), "LEAVE": {}},
    "FieldOfManSizedHoles": {"RESIST": dict(remove=2, curse=1), "ENTER_YOUR_HOLE": dict(enchant=1)},
    "GraveOfTheForgotten": {"ACCEPT": dict(get_relic="ForgottenSoul"), "CONFRONT": dict(curse=1, enchant=1)},
    "HungryForMushrooms": {"BIG_MUSHROOM": dict(get_relic="BigMushroom", max_gain=20),
                          "FRAGRANT_MUSHROOM": dict(get_relic="FragrantMushroom", damage=15, upgrade=2)},
    "JungleMazeAdventure": {"SOLO_QUEST": dict(damage=18, gold="SoloGold"), "JOIN_FORCES": dict(gold="JoinForcesGold")},
    "LostWisp": {"CLAIM": dict(curse=1, get_relic="LostWisp"), "SEARCH": dict(gold="Gold")},
    "LuminousChoir": {"OFFER_TRIBUTE": dict(pay="Gold", relics=1), "REACH_INTO_THE_FLESH": dict(remove=2, curse=1)},
    "MorphicGrove": {"GROUP": dict(pay="AllGold", transform=2), "LONER": dict(max_gain=5)},
    "PotionCourier": {"GRAB": dict(get_potion="FoulPotion", potions=3), "RANSACK": dict(potions=1)},
    "PunchOff": {"NAB": dict(curse=1, relics=1), "TAKE_THEM": dict(relics=1, potions=1), "FIGHT": dict(relics=1, potions=1)},
    "RanwidTheElder": {"POTION": dict(give_potion="@", relics=1), "RELIC": dict(give_relic="@", relics=2),
                       "GOLD": dict(pay=100, relics=1)},
    "RelicTrader": {"TRADE": dict(give_relic="@", get_relic="@"), "DONE": {}},
    "RoomFullOfCheese": {"GORGE": dict(cards=2, choices=8), "SEARCH": dict(damage=14, get_relic="ChosenCheese")},
    "RoundTeaParty": {"ENJOY_TEA": dict(heal="MissingHP", get_relic="RoyalPoison"),
                      "PICK_FIGHT": dict(damage=11, relics=1), "CONTINUE_FIGHT": dict(damage=11, relics=1)},
    "SapphireSeed": {"EAT": dict(heal=9, upgrade=1), "PLANT": dict(enchant=1)},
    "SelfHelpBook": {**{t: dict(enchant=1, amount=2) for t in ("READ_THE_BACK", "READ_PASSAGE", "READ_ENTIRE_BOOK")},
                     "NO_OPTIONS": {}},
    "SlipperyBridge": {"HOLD_ON": dict(damage="HpLoss"), "OVERCOME": dict(remove=1, give_card="@")},
    "SpiralingWhirlpool": {"DRINK": dict(heal="Heal"), "OBSERVE": dict(enchant=1)},
    "SpiritGrafter": {"LET_IT_IN": dict(heal=25), "REJECTION": dict(upgrade=1, damage=10)},
    "StoneOfAllTime": {"LIFT": dict(give_potion="@", max_gain=10), "PUSH": dict(damage=6, enchant=1, amount=8)},
    "SunkenStatue": {"DIVE_INTO_WATER": dict(damage=7, gold="Gold"), "GRAB_SWORD": dict(get_relic="SwordOfStone")},
    "SunkenTreasury": {"FIRST_CHEST": dict(gold="SmallChestGold"), "SECOND_CHEST": dict(gold="LargeChestGold", curse=1)},
    "TabletOfTruth": {"DECIPHER": dict(max_loss="DecipherMaxHpLoss"), "GIVE_UP": {}, "SMASH": dict(heal=20)},
    "TeaMaster": {"BONE_TEA": dict(pay=50, get_relic="BoneTea"), "EMBER_TEA": dict(pay=150, get_relic="EmberTea"),
                  "TEA_OF_DISCOURTESY": dict(get_relic="TeaOfDiscourtesy")},
    "TheFutureOfPotions": {"POTION": dict(give_potion="@", choices=3)},
    "TheLanternKey": {"RETURN_THE_KEY": dict(gold=100), "KEEP_THE_KEY": {}, "FIGHT": {}},
    "TheLegendsWereTrue": {"NAB_THE_MAP": dict(get_card="SpoilsMap"), "SLOWLY_FIND_AN_EXIT": dict(damage=8, potions=1)},
    "ThisOrThat": {"PLAIN": dict(damage=6, gold="Gold"), "ORNATE": dict(relics=1, curse=1)},
    "TrashHeap": {"DIVE_IN": dict(damage=8, relics=1), "GRAB": dict(gold=100, cards=1)},
    "UnrestSite": {"REST": dict(heal="Heal", curse=1), "KILL": dict(max_loss=8, relics=1)},
    "WarHistorianRepy": {k + t: v for k in ("", "SECOND_") for t, v in
                         (("UNLOCK_CHEST", dict(potions=2, relics=2)), ("UNLOCK_CAGE", dict(get_relic="HistoryCourse")))},
    "WaterloggedScriptorium": {"BLOODY_INK": dict(max_gain=6), "TENTACLE_QUILL": dict(pay=55, enchant=1),
                               "PRICKLY_SPONGE": dict(pay=99, enchant=2)},
    "WelcomeToWongos": {"BARGAIN_BIN": dict(pay=100, relics=1), "FEATURED_ITEM": dict(pay=200, get_relic="@"),
                        "MYSTERY_BOX": dict(pay=300, get_relic="WongosMysteryTicket"), "LEAVE": {}},
    "Wellspring": {"BOTTLE": dict(potions=1), "BATHE": dict(remove=1, curse=1)},
    "WhisperingHollow": {"GOLD": dict(pay="Gold", potions=2), "HUG": dict(damage=9, transform=1)},
    "ZenWeaver": {"BREATHING_TECHNIQUES": dict(pay=50, cards=2), "EMOTIONAL_AWARENESS": dict(pay=125, remove=1),
                  "ARACHNID_ACUPUNCTURE": dict(pay=250, remove=2)},
}

RULES.update({
    "Bugslayer": {"EXTERMINATION": dict(get_card="Exterminate"), "SQUASH": dict(get_card="Squash")},
    "InfestedAutomaton": {"STUDY": dict(cards=1, power=1), "TOUCH_CORE": dict(cards=1)},
    "Reflections": {"TOUCH_A_MIRROR": dict(upgrade=4, downgrade=2), "SHATTER": dict(curse=1, cards="DeckSize")},
    "Symbiote": {"APPROACH": dict(enchant=1), "KILL_WITH_FIRE": dict(transform=1)},
    "WoodCarvings": {"BIRD": dict(transform=1, get_card="Peck"), "TORUS": dict(transform=1, get_card="ToricToughness"),
                     "SNAKE": dict(enchant=1)},
    "TinkerTime": {t: {} for t in ("CHOOSE_CARD_TYPE ATTACK SKILL POWER SAPPING VIOLENCE CHOKING "
                                   "ENERGIZED WISDOM CHAOS EXPERTISE CURIOUS IMPROVEMENT").split()},
    # The player has not seen the verdict's consequences yet.
    "Trial": {t: {} for t in ("ACCEPT REJECT DOUBLE_DOWN MERCHANT_GUILTY MERCHANT_INNOCENT NOBLE_GUILTY "
                              "NOBLE_INNOCENT NONDESCRIPT_GUILTY NONDESCRIPT_INNOCENT").split()},
})

DISHES = dict(CAVIAR=dict(max_gain=4), SPICY_SNAPPY=dict(upgrade=1), JELLY_LIVER=dict(transform=1),
              FRIED_EEL=dict(cards=1), SUSPICIOUS_CONDIMENT=dict(potions=1), CLAM_ROLL=dict(heal=10),
              GOLDEN_FYSH=dict(pay=0, gold=75), SEAPUNK_SALAD=dict(get_card="FeedingFrenzy"))


def resolve(action, state):
    event, tag, key = action["event_id"], action["tag"], action["text_key"]
    expected = visible_tag(key, event, second=tag.startswith("SECOND_"))
    if not key or not tag or expected != tag:
        raise ValueError(f"invalid event option {event}/{key}/{tag}")
    if ".pages." in key and key.split(".")[0].title().replace("_", "") != event:
        raise ValueError(f"event key mismatch {event}/{key}")
    data = action["offer"]
    if not isinstance(data, dict):
        raise ValueError(f"missing offer for {key}")
    fields = RULES[event][tag].copy()
    if event == "ColorfulPhilosophers" and key.rsplit(".", 1)[-1] not in (
            "NECROBINDER", "IRONCLAD", "REGENT", "SILENT", "DEFECT"):
        raise ValueError(f"unknown color {key}")
    if event == "DollRoom" and tag == "TAKE" and data["get_relic"] not in (
            "DaughterOfTheWind", "MrStruggles", "BingBong"):
        raise ValueError(f"unknown doll {key}")
    if event == "FakeMerchant" and tag == "BUY" and (
            key.rsplit(".", 1)[-1].replace("_", "").lower() != data["get_relic"].lower()):
        raise ValueError(f"incorrect merchant identity {key}")
    if event == "ColossalFlower" and tag in ("EXTRACT_CURRENT_PRIZE", "REACH_DEEPER"):
        stage = {"1": 1, "2": 2}[key[-1]]
        fields["stage"] = stage
        if tag == "REACH_DEEPER":
            fields["damage"] = 4 + stage
        else:
            fields["gold"] = 35 if stage == 1 else 75
    elif event == "TabletOfTruth" and tag == "DECIPHER":
        page = key.split(".")[2]
        stage = 1 if page == "INITIAL" else int(page.split("_")[1]) + 1
        if not 1 <= stage <= 5:
            raise ValueError(f"unknown decipher page {key}")
        fields["stage"] = stage
        fields["all_upgrades" if stage == 5 else "upgrade"] = 1
    elif event == "EndlessConveyor" and tag == "GRAB":
        fields.update(DISHES[key.rsplit(".", 1)[1]])
    elif event == "TheFutureOfPotions":
        fields[{"Attack": "attack", "Power": "power", "Skill": "skill"}[data["card_type"]]] = 1
    elif event == "TinkerTime" and tag in ("ATTACK", "SKILL", "POWER"):
        fields[tag.lower()] = 1
    for field, value in fields.items():
        if field in ROLES:
            if value == "@":
                fields[field] = data[field]
            continue
        if value == "AllGold":
            value = state["gold"]
        elif value == "MissingHP":
            value = state["max_hp"] - state["hp"]
        elif value == "DeckSize":
            value = len(state["deck"])
        elif isinstance(value, str):
            value = data[value]
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError(f"invalid {field} in {key}: {value}")
        fields[field] = value
    for role, field in (("get_relic", "relics"), ("get_card", "cards"), ("get_potion", "potions")):
        if role in fields:
            fields.setdefault(field, 1)
    return fields
