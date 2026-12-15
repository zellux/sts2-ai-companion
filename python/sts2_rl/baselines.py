"""M1 baseline policies: uniform random legal & lethal-first intent-aware defense heuristic."""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from .encoder import CombatEncoder, _enemy_incoming_attack, _powers_map


class BasePolicy:
    name: str = "base"

    def act(
        self,
        raw_state: dict[str, Any],
        state_vec: np.ndarray,
        action_feats: np.ndarray,
        action_mask: np.ndarray,
        rng: random.Random,
    ) -> int:
        raise NotImplementedError


class RandomLegalPolicy(BasePolicy):
    name = "random_legal"

    def act(
        self,
        raw_state: dict[str, Any],
        state_vec: np.ndarray,
        action_feats: np.ndarray,
        action_mask: np.ndarray,
        rng: random.Random,
    ) -> int:
        valid = np.flatnonzero(action_mask)
        return int(valid[rng.randrange(len(valid))])


class HeuristicPolicy(BasePolicy):
    """M1 rule baseline: prioritize lethal kills, then defend against incoming intent, then attack."""

    name = "heuristic_lethal_defend"

    def __init__(self, encoder: CombatEncoder | None = None):
        self.encoder = encoder or CombatEncoder()

    def act(
        self,
        raw_state: dict[str, Any],
        state_vec: np.ndarray,
        action_feats: np.ndarray,
        action_mask: np.ndarray,
        rng: random.Random,
    ) -> int:
        actions = raw_state["actions"]
        hand = raw_state["hand"]
        player = raw_state["player"]
        player_powers = _powers_map(player.get("powers", []))
        player_block = int(player["block"])

        enemy_by_id: dict[int, tuple[dict[str, Any], dict[str, int], int]] = {}
        total_incoming = 0
        for e in raw_state["enemies"]:
            ep = _powers_map(e.get("powers", []))
            _, _, tot_atk = _enemy_incoming_attack(e)
            if int(e["hp"]) > 0:
                total_incoming += tot_atk
            enemy_by_id[int(e["id"])] = (e, ep, tot_atk)

        total_incoming += max(0, player_powers.get("Constrict", 0))
        unblocked_incoming = max(0, total_incoming - player_block)

        end_idx = 0
        lethal_candidates: list[tuple[tuple[float, ...], int]] = []
        defend_candidates: list[tuple[tuple[float, ...], int]] = []
        bash_candidates: list[tuple[tuple[float, ...], int]] = []
        attack_candidates: list[tuple[tuple[float, ...], int]] = []

        for idx, act in enumerate(actions):
            if act["type"] == "end":
                end_idx = idx
                continue
            card = hand[int(act["slot"])]
            t_id = act.get("target")
            t_entry = enemy_by_id.get(int(t_id)) if t_id is not None else None
            t_enemy = t_entry[0] if t_entry is not None else None
            t_powers = t_entry[1] if t_entry is not None else None
            t_atk = t_entry[2] if t_entry is not None else 0

            est_dmg, est_hp_dmg, is_lethal, est_blk, useful_blk, applies_vuln = (
                self.encoder.estimate_card_effects(
                    card, player_powers, t_enemy, t_powers, unblocked_incoming
                )
            )
            cost = int(card["cost"])

            if is_lethal > 0.5 and t_enemy is not None:
                # Prefer killing enemies that deal the most incoming damage, using cheapest card.
                score = (float(t_atk), -float(cost), -est_dmg)
                lethal_candidates.append((score, idx))
            elif est_blk > 0 and useful_blk > 0:
                score = (useful_blk, -float(cost))
                defend_candidates.append((score, idx))
            elif applies_vuln > 0 and t_enemy is not None and t_powers is not None:
                # Don't waste Bash on Slippery or already-Vulnerable low-HP targets.
                already_vuln = 1 if t_powers.get("Vulnerable", 0) > 0 else 0
                is_slippery = 1 if t_powers.get("Slippery", 0) > 0 else 0
                t_hp = int(t_enemy["hp"])
                if not already_vuln and not is_slippery and t_hp >= 15:
                    score = (float(t_hp), float(t_atk), est_hp_dmg)
                    bash_candidates.append((score, idx))
                elif est_hp_dmg > 0:
                    score = (float(t_atk > 0), -float(t_hp), est_hp_dmg)
                    attack_candidates.append((score, idx))
            elif est_hp_dmg > 0 and t_enemy is not None:
                t_hp = int(t_enemy["hp"])
                t_slippery = 1 if (t_powers and t_powers.get("Slippery", 0) > 0) else 0
                # Focus-fire lowest-HP attacking enemy (or break Slippery with cheap attacks).
                score = (float(t_atk > 0), -float(t_hp), est_hp_dmg, float(t_slippery))
                attack_candidates.append((score, idx))

        # 1. Lethal kill first
        if lethal_candidates:
            lethal_candidates.sort(key=lambda x: x[0], reverse=True)
            return lethal_candidates[0][1]

        # 2. Defend against unblocked incoming damage
        if unblocked_incoming > 0 and defend_candidates:
            defend_candidates.sort(key=lambda x: x[0], reverse=True)
            return defend_candidates[0][1]

        # 3. Apply Vulnerable via Bash before Strikes if useful
        if bash_candidates:
            bash_candidates.sort(key=lambda x: x[0], reverse=True)
            return bash_candidates[0][1]

        # 4. Play best attack
        if attack_candidates:
            attack_candidates.sort(key=lambda x: x[0], reverse=True)
            return attack_candidates[0][1]

        # 5. End turn (avoid wasting energy on Slimed or zero-value Defends)
        return end_idx
