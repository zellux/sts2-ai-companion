"""Stage 4 full-run protocol, seed splits, and structured macro observation encoder."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import CONTRACTS_DIR
from ..stage2.protocol import Stage2Protocol, load_stage2_protocol

STAGE4_SEEDS_PATH = CONTRACTS_DIR / "stage4_seeds.json"
STAGE4_PROTOCOL_PATH = CONTRACTS_DIR / "stage4_protocol.json"

MAX_MACRO_ACTIONS = 40

MACRO_PHASES = [
    "ancient",
    "event",
    "map",
    "rewards",
    "card_select",
    "bundles",
    "rest_site",
    "treasure",
    "shop",
    "unsupported",
]

MACRO_ACTION_TYPES = [
    "__UNKNOWN__",
    "ancient_option",
    "event_option",
    "choose_node",
    "claim_reward",
    "pick_card",
    "skip_reward",
    "card_alternative",
    "rest_option",
    "use_potion",
    "select_card",
    "deselect_card",
    "confirm_select",
    "cancel_select",
    "take_relic",
    "buy_card",
    "buy_relic",
    "buy_potion",
    "remove_card",
    "select_bundle",
    "proceed",
]

MAP_POINT_TYPES = [
    "__UNKNOWN__",
    "Monster",
    "Elite",
    "RestSite",
    "Shop",
    "Treasure",
    "Unknown",
    "Boss",
    "Ancient",
]

REST_KINDS = [
    "__UNKNOWN__",
    "HEAL",
    "SMITH",
    "LIFT",
    "DIG",
    "HATCH",
    "KINDLE",
    "CLONE",
    "COOK",
]

REWARD_KINDS = [
    "__UNKNOWN__",
    "gold",
    "potion",
    "relic",
    "wax_relic",
    "card",
    "special_card",
]

SELECT_PURPOSES = [
    "__UNKNOWN__",
    "upgrade",
    "remove",
    "add",
    "transform",
    "enchant",
    "clone",
    "other",
]

BOSS_IDS = [
    "__UNKNOWN__",
    "CEREMONIAL_BEAST_BOSS",
    "THE_KIN_BOSS",
    "VANTOM_BOSS",
]


def load_stage4_seeds(path: Path = STAGE4_SEEDS_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = {
        "protocol_version": "run-v1",
        "stage": "stage4-full-run",
        "game_version": "sts2-0.111.0",
        "character": "Ironclad",
        "ascension": 0,
        "act1": "Overgrowth",
        "train_prefix": "S4TR",
        "train_seed_count": 100000,
        "dev": [f"S4DEV{i}" for i in range(60)],
        "test": [f"S4TST{i}" for i in range(140)],
        "multi_act_probe": [f"S4ACT{i}" for i in range(60)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


@dataclass(frozen=True)
class Stage4MacroSpec:
    stage2: Stage2Protocol
    phase_to_idx: dict[str, int]
    act_type_to_idx: dict[str, int]
    point_type_to_idx: dict[str, int]
    rest_kind_to_idx: dict[str, int]
    reward_kind_to_idx: dict[str, int]
    purpose_to_idx: dict[str, int]
    boss_to_idx: dict[str, int]
    max_actions: int = MAX_MACRO_ACTIONS


def load_stage4_spec() -> Stage4MacroSpec:
    s2 = load_stage2_protocol()
    return Stage4MacroSpec(
        stage2=s2,
        phase_to_idx={k: i for i, k in enumerate(MACRO_PHASES)},
        act_type_to_idx={k: i for i, k in enumerate(MACRO_ACTION_TYPES)},
        point_type_to_idx={k: i for i, k in enumerate(MAP_POINT_TYPES)},
        rest_kind_to_idx={k: i for i, k in enumerate(REST_KINDS)},
        reward_kind_to_idx={k: i for i, k in enumerate(REWARD_KINDS)},
        purpose_to_idx={k: i for i, k in enumerate(SELECT_PURPOSES)},
        boss_to_idx={k: i for i, k in enumerate(BOSS_IDS)},
        max_actions=MAX_MACRO_ACTIONS,
    )


class MacroEncoder:
    """Encodes visible out-of-combat run state + dynamic legal macro actions into fixed tensors."""

    def __init__(self, spec: Stage4MacroSpec | None = None):
        self.spec = spec or load_stage4_spec()
        s2 = self.spec.stage2
        self.num_cards = len(s2.card_to_idx)
        self.num_relics = len(s2.relic_to_idx)
        self.num_potions = len(s2.potion_to_idx)
        self.max_relics = 16
        self.max_potions = 3
        self.max_actions = self.spec.max_actions

        # State vector: 18 run scalars + phase one-hot (10) + boss one-hot (4) + deck composition (num_cards)
        self.run_scalar_dim = 18 + len(MACRO_PHASES) + len(BOSS_IDS)
        self.state_dim = self.run_scalar_dim + self.num_cards
        # Action features: action_type (21) + point_type (9) + rest_kind (9) + reward_kind (7)
        # + purpose (8) + card_type (7) + 19 continuous/lookahead/price/card features = 80
        self.action_feat_dim = (
            len(MACRO_ACTION_TYPES)
            + len(MAP_POINT_TYPES)
            + len(REST_KINDS)
            + len(REWARD_KINDS)
            + len(SELECT_PURPOSES)
            + len(s2.card_type_to_idx)
            + 19
        )

    def encode(self, run_state: dict[str, Any]) -> dict[str, np.ndarray]:
        sp = self.spec
        s2 = sp.stage2

        hp = float(run_state["hp"])
        max_hp = max(1.0, float(run_state["max_hp"]))
        gold = float(run_state["gold"])
        deck = run_state.get("deck", [])
        relics = run_state.get("relics", [])
        potions = run_state.get("potions", [])
        deck_len = max(1, len(deck))

        n_atk = sum(1 for c in deck if c.get("card_type") == "Attack")
        n_skl = sum(1 for c in deck if c.get("card_type") == "Skill")
        n_pwr = sum(1 for c in deck if c.get("card_type") == "Power")
        n_crs = sum(1 for c in deck if c.get("card_type") in ("Curse", "Status"))
        n_upg = sum(1 for c in deck if int(c.get("upgraded", 0)) > 0)
        n_strikes = sum(1 for c in deck if c.get("kind") == "StrikeIronclad")
        n_defends = sum(1 for c in deck if c.get("kind") == "DefendIronclad")

        state_vec = np.zeros(self.state_dim, dtype=np.float32)
        state_vec[0] = float(run_state["act_index"]) / 3.0
        state_vec[1] = float(run_state["act_floor"]) / 17.0
        state_vec[2] = float(run_state["total_floor"]) / 50.0
        state_vec[3] = hp / 100.0
        state_vec[4] = max_hp / 100.0
        state_vec[5] = hp / max_hp
        state_vec[6] = min(5.0, gold / 200.0)
        state_vec[7] = float(run_state.get("max_energy", 3)) / 5.0
        state_vec[8] = float(len(potions)) / max(1.0, float(run_state.get("potion_slots", 3)))
        state_vec[9] = float(len(relics)) / 10.0
        state_vec[10] = float(len(deck)) / 25.0
        state_vec[11] = float(n_atk) / float(deck_len)
        state_vec[12] = float(n_skl) / float(deck_len)
        state_vec[13] = float(n_pwr) / float(deck_len)
        state_vec[14] = float(n_crs) / float(deck_len)
        state_vec[15] = float(n_upg) / float(deck_len)
        state_vec[16] = float(n_strikes) / 5.0
        state_vec[17] = float(n_defends) / 4.0

        off = 18
        ph_idx = sp.phase_to_idx.get(run_state.get("phase", ""), -1)
        if ph_idx >= 0:
            state_vec[off + ph_idx] = 1.0
        off += len(MACRO_PHASES)

        b_idx = sp.boss_to_idx.get(run_state.get("boss_id", "__UNKNOWN__"), 0)
        state_vec[off + b_idx] = 1.0
        off += len(BOSS_IDS)

        inv_deck = 1.0 / float(deck_len)
        for c in deck:
            c_idx = s2.card_to_idx.get(c.get("kind", "__UNKNOWN__"), 1)
            state_vec[off + c_idx] += inv_deck

        relic_ids = np.zeros(self.max_relics, dtype=np.int64)
        for i, r in enumerate(relics[: self.max_relics]):
            relic_ids[i] = s2.relic_to_idx.get(r.get("kind", "__UNKNOWN__"), 1)

        potion_ids = np.zeros(self.max_potions, dtype=np.int64)
        for i, p in enumerate(potions[: self.max_potions]):
            potion_ids[i] = s2.potion_to_idx.get(p.get("kind", "__UNKNOWN__"), 1)

        actions = run_state.get("actions", [])
        action_card_ids = np.zeros(self.max_actions, dtype=np.int64)
        action_relic_ids = np.zeros(self.max_actions, dtype=np.int64)
        action_potion_ids = np.zeros(self.max_actions, dtype=np.int64)
        action_feats = np.zeros((self.max_actions, self.action_feat_dim), dtype=np.float32)
        action_mask = np.zeros(self.max_actions, dtype=bool)

        for idx, act in enumerate(actions[: self.max_actions]):
            action_mask[idx] = True
            row = action_feats[idx]
            atype = act.get("type", "__UNKNOWN__")
            o = 0
            row[o + sp.act_type_to_idx.get(atype, 0)] = 1.0
            o += len(MACRO_ACTION_TYPES)

            if atype == "choose_node":
                row[o + sp.point_type_to_idx.get(act.get("point_type", "__UNKNOWN__"), 0)] = 1.0
            o += len(MAP_POINT_TYPES)

            if atype == "rest_option":
                row[o + sp.rest_kind_to_idx.get(act.get("kind", "__UNKNOWN__"), 0)] = 1.0
            o += len(REST_KINDS)

            if atype in ("claim_reward", "skip_reward"):
                row[o + sp.reward_kind_to_idx.get(act.get("reward_kind", "__UNKNOWN__"), 0)] = 1.0
            o += len(REWARD_KINDS)

            if atype == "select_card":
                row[o + sp.purpose_to_idx.get(act.get("purpose", "__UNKNOWN__"), 0)] = 1.0
            o += len(SELECT_PURPOSES)

            card = act.get("card")
            if isinstance(card, dict):
                action_card_ids[idx] = s2.card_to_idx.get(card.get("kind", "__UNKNOWN__"), 1)
                row[o + s2.card_type_to_idx.get(card.get("card_type", "__UNKNOWN__"), 0)] = 1.0
            o += len(s2.card_type_to_idx)

            # Continuous & contextual action features (19 dims)
            if isinstance(card, dict):
                row[o + 0] = min(2.0, max(0.0, float(card.get("cost", 0))) / 5.0)
                row[o + 1] = 1.0 if int(card.get("upgraded", 0)) > 0 else 0.0
                row[o + 2] = 1.0 if card.get("upgradable") else 0.0
                row[o + 3] = 1.0 if card.get("is_x_cost") else 0.0
                # Count copies already in deck (helps avoid over-bloating duplicates)
                same_cnt = sum(1 for dc in deck if dc.get("kind") == card.get("kind"))
                row[o + 4] = min(3.0, float(same_cnt)) / 3.0

            if atype == "choose_node":
                la = act.get("lookahead", {})
                row[o + 5] = float(act.get("col", 3)) / 6.0
                row[o + 6] = float(act.get("row", 0)) / 16.0
                row[o + 7] = float(la.get("monsters_4", 0)) / 6.0
                row[o + 8] = float(la.get("elites_4", 0)) / 3.0
                row[o + 9] = float(la.get("rests_4", 0)) / 3.0
                row[o + 10] = float(la.get("shops_4", 0)) / 2.0
                row[o + 11] = float(la.get("unknowns_4", 0)) / 4.0
                row[o + 12] = float(la.get("dist_rest", 9)) / 9.0
                row[o + 13] = float(la.get("dist_elite", 9)) / 9.0
                row[o + 14] = float(la.get("dist_shop", 9)) / 9.0

            price = float(act.get("price", 0))
            if price > 0:
                row[o + 15] = min(3.0, price / 200.0)
                row[o + 16] = min(2.0, price / max(1.0, gold))
            if act.get("on_sale"):
                row[o + 17] = 1.0
            if atype == "rest_option":
                row[o + 18] = float(act.get("heal_amount", 0)) / max_hp
            elif atype == "claim_reward" and act.get("reward_kind") == "gold":
                row[o + 18] = float(act.get("gold", 0)) / 100.0
            elif atype == "event_option":
                row[o + 18] = float(act.get("index", 0)) / 4.0

            # Entity IDs for relics/potions
            if atype in ("ancient_option", "take_relic"):
                action_relic_ids[idx] = s2.relic_to_idx.get(act.get("relic_kind", "__UNKNOWN__"), 1)
            elif atype == "buy_relic" or (atype == "claim_reward" and act.get("reward_kind") in ("relic", "wax_relic")):
                action_relic_ids[idx] = s2.relic_to_idx.get(act.get("kind", "__UNKNOWN__"), 1)
            elif atype in ("buy_potion", "use_potion") or (atype == "claim_reward" and act.get("reward_kind") == "potion"):
                action_potion_ids[idx] = s2.potion_to_idx.get(act.get("kind", "__UNKNOWN__"), 1)

        return {
            "state_vec": state_vec,
            "relic_ids": relic_ids,
            "potion_ids": potion_ids,
            "action_card_ids": action_card_ids,
            "action_relic_ids": action_relic_ids,
            "action_potion_ids": action_potion_ids,
            "action_feats": action_feats,
            "action_mask": action_mask,
        }

    def tensor_spec(self) -> dict[str, int]:
        return {
            "state_dim": self.state_dim,
            "num_cards": self.num_cards,
            "num_relics": self.num_relics,
            "num_potions": self.num_potions,
            "max_relics": self.max_relics,
            "max_potions": self.max_potions,
            "max_actions": self.max_actions,
            "action_feat_dim": self.action_feat_dim,
        }


MACRO_OBS_KEYS = (
    "state_vec",
    "relic_ids",
    "potion_ids",
    "action_card_ids",
    "action_relic_ids",
    "action_potion_ids",
    "action_feats",
    "action_mask",
)
