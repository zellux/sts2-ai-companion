"""Stage 2 protocol contract, realistic Act 1 loadout sampler, and fixed seed splits."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any

_PYTHON_DIR = str(Path(__file__).resolve().parents[2])
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from combat import Combat  # noqa: E402
from ..protocol import CONTRACTS_DIR, ProtocolError  # noqa: E402

STAGE2_PROTOCOL_PATH = CONTRACTS_DIR / "stage2_protocol.json"
STAGE2_SEEDS_PATH = CONTRACTS_DIR / "stage2_seeds.json"

SEEN_ENCOUNTERS = [
    # 13 Normal Monsters
    "FUZZY_WURM_CRAWLER_WEAK",
    "NIBBITS_WEAK",
    "SHRINKER_BEETLE_WEAK",
    "CUBEX_CONSTRUCT_NORMAL",
    "FLYCONID_NORMAL",
    "FOGMOG_NORMAL",
    "INKLETS_NORMAL",
    "MAWLER_NORMAL",
    "NIBBITS_NORMAL",
    "OVERGROWTH_CRAWLERS",
    "RUBY_RAIDERS_NORMAL",
    "SLIMES_NORMAL",
    "VINE_SHAMBLER_NORMAL",
    # 2 Elites
    "BYGONE_EFFIGY_ELITE",
    "PHROG_PARASITE_ELITE",
    # 2 Bosses
    "CEREMONIAL_BEAST_BOSS",
    "THE_KIN_BOSS",
]

UNSEEN_ENCOUNTERS = [
    # 3 Normal Monsters + 1 Unseen Elite + 1 Unseen Boss
    "SLIMES_WEAK",
    "SLITHERING_STRANGLER_NORMAL",
    "SNAPPING_JAXFRUIT_NORMAL",
    "BYRDONIS_ELITE",
    "VANTOM_BOSS",
]

EXTRA_STATUS_CURSE_CARDS = [
    "Burn",
    "Dazed",
    "Slimed",
    "Void",
    "Wound",
    "AscendersBane",
    "Clumsy",
    "Decay",
    "Doubt",
    "Injury",
    "Normality",
    "Pain",
    "Parasite",
    "Regret",
    "Shame",
    "Writhe",
]

# Top combat powers relevant across Act 1 Monsters, Elites, Bosses, Ironclad cards & relics
STAGE2_POWERS = [
    "__UNKNOWN__",
    "Strength",
    "Dexterity",
    "Vulnerable",
    "Weak",
    "Frail",
    "Artifact",
    "Constrict",
    "Shrink",
    "Slippery",
    "Tangled",
    "Minion",
    "Illusion",
    "Ritual",
    "Thorns",
    "Metallicize",
    "PlatedArmor",
    "Barricade",
    "Corruption",
    "DarkEmbrace",
    "DemonForm",
    "FeelNoPain",
    "FlameBarrier",
    "Juggernaut",
    "Rage",
    "Rupture",
    "Brutality",
    "Combust",
    "NoDraw",
    "Vigor",
    "Blur",
    "Intangible",
    "Regen",
    "CurlUp",
    "Enrage",
    "Angry",
    "SharpHide",
    "SporeCloud",
    "Split",
    "Entangled",
]

STAGE2_INTENTS = [
    "__UNKNOWN__",
    "Attack",
    "Buff",
    "Debuff",
    "DebuffStrong",
    "Defend",
    "Heal",
    "StatusCard",
    "CardDebuff",
    "Summon",
    "Sleep",
    "Stun",
    "Escape",
    "DeathBlow",
    "Hidden",
]

STAGE2_CARD_TYPES = [
    "__UNKNOWN__",
    "Attack",
    "Skill",
    "Power",
    "Status",
    "Curse",
    "Quest",
]

STAGE2_TARGET_TYPES = [
    "__UNKNOWN__",
    "None",
    "Self_",
    "AnyEnemy",
    "AllEnemies",
    "RandomEnemy",
]

STAGE2_PROMPT_TEXTS = [
    "__NONE__",
    "Own",
    "Discard",
    "Exhaust",
    "Transform",
    "Remove",
    "Upgrade",
    "Enchant",
    "UpgradeFromHand",
    "ChooseACard",
]

STAGE2_KEYWORDS = [
    "Exhaust",
    "Ethereal",
    "Innate",
    "Unplayable",
    "Retain",
    "Sly",
]


@dataclass(frozen=True)
class Stage2Protocol:
    raw: dict[str, Any]
    protocol_version: str
    game_version: str
    max_enemies: int
    max_hand: int
    max_relics: int
    max_potions: int
    max_actions: int
    max_steps: int
    seen_encounters: tuple[str, ...]
    unseen_encounters: tuple[str, ...]
    encounter_room: dict[str, str]
    card_to_idx: dict[str, int]
    relic_to_idx: dict[str, int]
    potion_to_idx: dict[str, int]
    power_to_idx: dict[str, int]
    intent_to_idx: dict[str, int]
    card_type_to_idx: dict[str, int]
    target_type_to_idx: dict[str, int]
    prompt_text_to_idx: dict[str, int]
    keyword_to_idx: dict[str, int]
    cards_by_rarity: dict[str, tuple[str, ...]]
    extra_relics: tuple[str, ...]
    usable_potions: tuple[str, ...]
    norm: dict[str, float]


def generate_stage2_protocol(out_path: Path = STAGE2_PROTOCOL_PATH) -> dict[str, Any]:
    """Query the live Rust bridge catalog and write contracts/stage2_protocol.json."""
    with Combat() as c:
        cat = c.list_catalog()

    enc_room = {e["id"]: e["room"] for e in cat["encounters"]}
    for eid in SEEN_ENCOUNTERS + UNSEEN_ENCOUNTERS:
        assert eid in enc_room, f"missing encounter {eid}"

    ironclad_cards = sorted({x["kind"] for x in cat["ironclad_cards"]})
    all_cards = ["__PAD__", "__UNKNOWN__"] + sorted(
        set(ironclad_cards) | set(EXTRA_STATUS_CURSE_CARDS)
    )
    all_relics = ["__PAD__", "__UNKNOWN__"] + sorted({x["kind"] for x in cat["relics"]})
    all_potions = ["__PAD__", "__UNKNOWN__"] + sorted({x["kind"] for x in cat["potions"]})

    cards_by_rarity: dict[str, list[str]] = {"Common": [], "Uncommon": [], "Rare": [], "Ancient": []}
    for x in cat["ironclad_cards"]:
        r = x["rarity"]
        if r in cards_by_rarity:
            cards_by_rarity[r].append(x["kind"])
    for k in cards_by_rarity:
        cards_by_rarity[k] = sorted(set(cards_by_rarity[k]))

    extra_relics = sorted({x["kind"] for x in cat["relics"] if x["kind"] != "BurningBlood"})
    usable_potions = sorted({x["kind"] for x in cat["potions"] if x["usage"] != "Automatic"})

    raw = {
        "protocol_version": "combat-v1",
        "stage": "stage2-complex-combat",
        "game_version": "sts2-0.111.0",
        "character": "Ironclad",
        "ascension": 0,
        "act": "OVERGROWTH",
        "limits": {
            "max_enemies": 5,
            "max_hand": 10,
            "max_relics": 8,
            "max_potions": 3,
            "max_actions": 64,
            "max_steps": 250,
        },
        "encounters": {
            "seen": SEEN_ENCOUNTERS,
            "unseen": UNSEEN_ENCOUNTERS,
            "room_by_id": enc_room,
        },
        "pools": {
            "cards_by_rarity": cards_by_rarity,
            "extra_relics": extra_relics,
            "usable_potions": usable_potions,
        },
        "vocab": {
            "cards": all_cards,
            "relics": all_relics,
            "potions": all_potions,
            "powers": STAGE2_POWERS,
            "intents": STAGE2_INTENTS,
            "card_types": STAGE2_CARD_TYPES,
            "target_types": STAGE2_TARGET_TYPES,
            "prompt_texts": STAGE2_PROMPT_TEXTS,
            "keywords": STAGE2_KEYWORDS,
        },
        "normalization": {
            "hp_scale": 80.0,
            "enemy_hp_scale": 150.0,
            "block_scale": 40.0,
            "damage_scale": 40.0,
            "energy_scale": 5.0,
            "round_scale": 20.0,
            "pile_scale": 25.0,
            "power_scale": 10.0,
            "hits_scale": 5.0,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    return raw


def load_stage2_protocol(path: Path = STAGE2_PROTOCOL_PATH) -> Stage2Protocol:
    if not path.exists():
        generate_stage2_protocol(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    v = raw["vocab"]
    lim = raw["limits"]
    return Stage2Protocol(
        raw=raw,
        protocol_version=raw["protocol_version"],
        game_version=raw["game_version"],
        max_enemies=int(lim["max_enemies"]),
        max_hand=int(lim["max_hand"]),
        max_relics=int(lim["max_relics"]),
        max_potions=int(lim["max_potions"]),
        max_actions=int(lim["max_actions"]),
        max_steps=int(lim["max_steps"]),
        seen_encounters=tuple(raw["encounters"]["seen"]),
        unseen_encounters=tuple(raw["encounters"]["unseen"]),
        encounter_room=dict(raw["encounters"]["room_by_id"]),
        card_to_idx={k: i for i, k in enumerate(v["cards"])},
        relic_to_idx={k: i for i, k in enumerate(v["relics"])},
        potion_to_idx={k: i for i, k in enumerate(v["potions"])},
        power_to_idx={k: i for i, k in enumerate(v["powers"])},
        intent_to_idx={k: i for i, k in enumerate(v["intents"])},
        card_type_to_idx={k: i for i, k in enumerate(v["card_types"])},
        target_type_to_idx={k: i for i, k in enumerate(v["target_types"])},
        prompt_text_to_idx={k: i for i, k in enumerate(v["prompt_texts"])},
        keyword_to_idx={k: i for i, k in enumerate(v["keywords"])},
        cards_by_rarity={k: tuple(val) for k, val in raw["pools"]["cards_by_rarity"].items()},
        extra_relics=tuple(raw["pools"]["extra_relics"]),
        usable_potions=tuple(raw["pools"]["usable_potions"]),
        norm={k: float(val) for k, val in raw["normalization"].items()},
    )


def sample_act1_loadout(
    protocol: Stage2Protocol,
    encounter: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Sample a realistic Act 1 Ironclad loadout scaled to room type (Monster / Elite / Boss)."""
    room = protocol.encounter_room[encounter]
    common = protocol.cards_by_rarity["Common"]
    uncommon = protocol.cards_by_rarity["Uncommon"]
    rare = protocol.cards_by_rarity["Rare"] + protocol.cards_by_rarity["Ancient"]

    def pick_card(upg_prob: float) -> str:
        r = rng.random()
        if r < 0.60:
            ck = rng.choice(common)
        elif r < 0.90:
            ck = rng.choice(uncommon)
        else:
            ck = rng.choice(rare)
        return ck + "+" if rng.random() < upg_prob else ck

    deck = ["StrikeIronclad"] * 5 + ["DefendIronclad"] * 4 + ["Bash"]

    if room == "Monster":
        n_remove = 1 if rng.random() < 0.25 else 0
        n_add = rng.randint(1, 7)
        upg_prob = 0.15
        bash_upg_prob = 0.20
        n_extra_relics = rng.randint(0, 2)
        n_potions = rng.choices([0, 1, 2], weights=[0.35, 0.45, 0.20])[0]
        hp = rng.randint(40, 80)
    elif room == "Elite":
        n_remove = 1 if rng.random() < 0.45 else 0
        n_add = rng.randint(4, 9)
        upg_prob = 0.25
        bash_upg_prob = 0.35
        n_extra_relics = rng.randint(1, 3)
        n_potions = rng.choices([0, 1, 2], weights=[0.15, 0.50, 0.35])[0]
        hp = rng.randint(45, 80)
    else:  # Boss
        n_remove = rng.choices([0, 1, 2], weights=[0.25, 0.50, 0.25])[0]
        n_add = rng.randint(6, 12)
        upg_prob = 0.35
        bash_upg_prob = 0.50
        n_extra_relics = rng.randint(2, 4)
        n_potions = rng.choices([1, 2, 3], weights=[0.30, 0.50, 0.20])[0]
        hp = rng.randint(50, 80)

    # Remove strikes from start of starter deck
    deck = deck[n_remove:]
    if rng.random() < bash_upg_prob:
        deck[-1] = "Bash+"
    for _ in range(n_add):
        deck.append(pick_card(upg_prob))

    relics = ["BurningBlood"] + rng.sample(list(protocol.extra_relics), n_extra_relics)
    potions = rng.sample(list(protocol.usable_potions), n_potions)

    return {
        "hp": hp,
        "max_hp": 80,
        "deck": deck,
        "relics": relics,
        "potions": potions,
    }


def validate_stage2_snapshot(state: dict[str, Any], protocol: Stage2Protocol) -> None:
    """Strictly validate Stage 2 snapshot; never silently truncate candidates."""
    if state.get("protocol_version") != protocol.protocol_version:
        raise ProtocolError(f"protocol mismatch: {state.get('protocol_version')!r}")
    if state.get("game_version") != protocol.game_version:
        raise ProtocolError(f"game_version mismatch: {state.get('game_version')!r}")
    if len(state.get("enemies", [])) > protocol.max_enemies:
        raise ProtocolError(f"enemies overflow: {len(state['enemies'])} > {protocol.max_enemies}")
    if len(state.get("hand", [])) > protocol.max_hand:
        raise ProtocolError(f"hand overflow: {len(state['hand'])} > {protocol.max_hand}")

    status = state.get("status")
    actions = state.get("actions", [])
    if status in ("play", "decision"):
        if not actions:
            raise ProtocolError(f"non-terminal snapshot ({status}) has empty actions")
        if len(actions) > protocol.max_actions:
            raise ProtocolError(f"actions overflow: {len(actions)} > {protocol.max_actions}")
        for idx, act in enumerate(actions):
            if act.get("type") not in ("play", "potion", "end", "choose_pick", "choose_done"):
                raise ProtocolError(f"unsupported action at {idx}: {act!r}")
    elif status in ("won", "lost", "unsupported"):
        if actions:
            raise ProtocolError(f"terminal snapshot ({status}) must have empty actions")
    else:
        raise ProtocolError(f"unknown status: {status!r}")


def build_stage2_seeds(protocol: Stage2Protocol) -> dict[str, Any]:
    """Build deterministic mutually-exclusive Stage 2 splits with pre-sampled loadouts."""
    seen_monsters = [e for e in protocol.seen_encounters if protocol.encounter_room[e] == "Monster"]
    seen_elites = [e for e in protocol.seen_encounters if protocol.encounter_room[e] == "Elite"]
    seen_bosses = [e for e in protocol.seen_encounters if protocol.encounter_room[e] == "Boss"]

    def make_balanced(start_seed: int, n_mon: int, n_eli: int, n_bos: int) -> list[dict[str, Any]]:
        cases: list[dict[str, Any]] = []
        idx = 0
        for pool, count in ((seen_monsters, n_mon), (seen_elites, n_eli), (seen_bosses, n_bos)):
            for i in range(count):
                seed = start_seed + idx
                enc = pool[i % len(pool)]
                rng = random.Random(seed * 7919 + 31)
                loadout = sample_act1_loadout(protocol, enc, rng)
                cases.append({"seed": seed, "encounter": enc, "room": protocol.encounter_room[enc], **loadout})
                idx += 1
        return cases

    def make_unseen(start_seed: int, total: int) -> list[dict[str, Any]]:
        cases: list[dict[str, Any]] = []
        pool = list(protocol.unseen_encounters)
        for i in range(total):
            seed = start_seed + i
            enc = pool[i % len(pool)]
            rng = random.Random(seed * 7919 + 53)
            loadout = sample_act1_loadout(protocol, enc, rng)
            cases.append({"seed": seed, "encounter": enc, "room": protocol.encounter_room[enc], **loadout})
        return cases

    return {
        "protocol_version": protocol.protocol_version,
        "stage": "stage2-complex-combat",
        "game_version": protocol.game_version,
        "train": {
            "seed_min": 100000,
            "seed_max": 1000000,
            "seen_monsters": seen_monsters,
            "seen_elites": seen_elites,
            "seen_bosses": seen_bosses,
            "room_weights": {"Monster": 0.45, "Elite": 0.30, "Boss": 0.25},
        },
        "dev": make_balanced(10000, 80, 80, 80),
        "test": make_balanced(20000, 200, 150, 150),
        "unseen_encounters": make_unseen(30000, 300),
    }


def load_stage2_seeds(path: Path = STAGE2_SEEDS_PATH) -> dict[str, Any]:
    if not path.exists():
        proto = load_stage2_protocol()
        seeds = build_stage2_seeds(proto)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")
        return seeds
    return json.loads(path.read_text(encoding="utf-8"))
