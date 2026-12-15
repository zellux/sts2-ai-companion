"""Stage 6 3-Act protocol, locked 100-seed blind test split, and 3-Act MacroEncoder."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import CONTRACTS_DIR
from ..stage2.protocol import Stage2Protocol, load_stage2_protocol
from ..stage4.protocol import (
    MACRO_ACTION_TYPES,
    MACRO_OBS_KEYS,
    MACRO_PHASES,
    MAP_POINT_TYPES,
    REST_KINDS,
    REWARD_KINDS,
    SELECT_PURPOSES,
)

STAGE6_SEEDS_PATH = CONTRACTS_DIR / "stage6_3act_seeds.json"

MAX_3ACT_ACTIONS = 48
MAX_3ACT_RELICS = 24
MAX_3ACT_POTIONS = 3

ALL_BOSS_IDS = [
    "__UNKNOWN__",
    # Act 1 Overgrowth
    "CEREMONIAL_BEAST_BOSS",
    "THE_KIN_BOSS",
    "VANTOM_BOSS",
    # Act 1 Underdocks
    "LAGAVULIN_MATRIARCH_BOSS",
    "SOUL_FYSH_BOSS",
    "WATERFALL_GIANT_BOSS",
    # Act 2 Hive
    "KAISER_CRAB_BOSS",
    "KNOWLEDGE_DEMON_BOSS",
    "THE_INSATIABLE_BOSS",
    # Act 3 Glory
    "AEONGLASS_BOSS",
    "QUEEN_BOSS",
    "TEST_SUBJECT_BOSS",
]


def load_stage6_seeds(path: Path = STAGE6_SEEDS_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = {
        "protocol_version": "run-v1",
        "stage": "stage6-three-act-baseline",
        "game_version": "sts2-0.111.0",
        "character": "Ironclad",
        "ascension": 0,
        "act1": "Overgrowth",
        "target_acts": 3,
        "train_prefix": "S6TR",
        "train_seed_count": 100000,
        "dev": [f"S6DEV{i}" for i in range(60)],
        "test": [f"S6TST{i}" for i in range(100)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


class ThreeActMacroEncoder:
    """Visible-only macro encoder supporting all 3 Acts (12 Bosses, up to 24 relics & 48 actions)."""

    def __init__(self, stage2: Stage2Protocol | None = None):
        self.s2 = stage2 or load_stage2_protocol()
        self.phase_to_idx = {k: i for i, k in enumerate(MACRO_PHASES)}
        self.act_type_to_idx = {k: i for i, k in enumerate(MACRO_ACTION_TYPES)}
        self.point_type_to_idx = {k: i for i, k in enumerate(MAP_POINT_TYPES)}
        self.rest_kind_to_idx = {k: i for i, k in enumerate(REST_KINDS)}
        self.reward_kind_to_idx = {k: i for i, k in enumerate(REWARD_KINDS)}
        self.purpose_to_idx = {k: i for i, k in enumerate(SELECT_PURPOSES)}
        self.boss_to_idx = {k: i for i, k in enumerate(ALL_BOSS_IDS)}

        self.num_cards = len(self.s2.card_to_idx)
        self.num_relics = len(self.s2.relic_to_idx)
        self.num_potions = len(self.s2.potion_to_idx)
        self.max_relics = MAX_3ACT_RELICS
        self.max_potions = MAX_3ACT_POTIONS
        self.max_actions = MAX_3ACT_ACTIONS

        # 18 scalars + 3 act one-hot + 10 phase one-hot + 13 boss one-hot + deck multiset
        self.state_dim = 18 + 3 + len(MACRO_PHASES) + len(ALL_BOSS_IDS) + self.num_cards
        self.action_feat_dim = (
            len(MACRO_ACTION_TYPES)
            + len(MAP_POINT_TYPES)
            + len(REST_KINDS)
            + len(REWARD_KINDS)
            + len(SELECT_PURPOSES)
            + len(self.s2.card_type_to_idx)
            + 19
        )

    def encode(self, run_state: dict[str, Any]) -> dict[str, np.ndarray]:
        s2 = self.s2
        hp = float(run_state["hp"])
        max_hp = max(1.0, float(run_state["max_hp"]))
        gold = float(run_state["gold"])
        act_idx = int(run_state["act_index"])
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
        state_vec[0] = float(act_idx) / 3.0
        state_vec[1] = float(run_state["act_floor"]) / 17.0
        state_vec[2] = float(run_state["total_floor"]) / 51.0
        state_vec[3] = hp / 100.0
        state_vec[4] = max_hp / 100.0
        state_vec[5] = hp / max_hp
        state_vec[6] = min(5.0, gold / 250.0)
        state_vec[7] = float(run_state.get("max_energy", 3)) / 5.0
        state_vec[8] = float(len(potions)) / max(1.0, float(run_state.get("potion_slots", 3)))
        state_vec[9] = float(len(relics)) / 20.0
        state_vec[10] = float(len(deck)) / 30.0
        state_vec[11] = float(n_atk) / float(deck_len)
        state_vec[12] = float(n_skl) / float(deck_len)
        state_vec[13] = float(n_pwr) / float(deck_len)
        state_vec[14] = float(n_crs) / float(deck_len)
        state_vec[15] = float(n_upg) / float(deck_len)
        state_vec[16] = float(n_strikes) / 5.0
        state_vec[17] = float(n_defends) / 4.0

        off = 18
        if 0 <= act_idx < 3:
            state_vec[off + act_idx] = 1.0
        off += 3

        ph_idx = self.phase_to_idx.get(run_state.get("phase", ""), -1)
        if ph_idx >= 0:
            state_vec[off + ph_idx] = 1.0
        off += len(MACRO_PHASES)

        b_idx = self.boss_to_idx.get(run_state.get("boss_id", "__UNKNOWN__"), 0)
        state_vec[off + b_idx] = 1.0
        off += len(ALL_BOSS_IDS)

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
            row[o + self.act_type_to_idx.get(atype, 0)] = 1.0
            o += len(MACRO_ACTION_TYPES)

            if atype == "choose_node":
                row[o + self.point_type_to_idx.get(act.get("point_type", "__UNKNOWN__"), 0)] = 1.0
            o += len(MAP_POINT_TYPES)

            if atype == "rest_option":
                row[o + self.rest_kind_to_idx.get(act.get("kind", "__UNKNOWN__"), 0)] = 1.0
            o += len(REST_KINDS)

            if atype in ("claim_reward", "skip_reward"):
                row[o + self.reward_kind_to_idx.get(act.get("reward_kind", "__UNKNOWN__"), 0)] = 1.0
            o += len(REWARD_KINDS)

            if atype == "select_card":
                row[o + self.purpose_to_idx.get(act.get("purpose", "__UNKNOWN__"), 0)] = 1.0
            o += len(SELECT_PURPOSES)

            card = act.get("card")
            if isinstance(card, dict):
                action_card_ids[idx] = s2.card_to_idx.get(card.get("kind", "__UNKNOWN__"), 1)
                row[o + s2.card_type_to_idx.get(card.get("card_type", "__UNKNOWN__"), 0)] = 1.0
            o += len(s2.card_type_to_idx)

            if isinstance(card, dict):
                row[o + 0] = min(2.0, max(0.0, float(card.get("cost", 0))) / 5.0)
                row[o + 1] = 1.0 if int(card.get("upgraded", 0)) > 0 else 0.0
                row[o + 2] = 1.0 if card.get("upgradable") else 0.0
                row[o + 3] = 1.0 if card.get("is_x_cost") else 0.0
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
