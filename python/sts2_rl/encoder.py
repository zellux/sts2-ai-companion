"""Deterministic visible-state and candidate-action encoder shared by training and export."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .protocol import CombatProtocol, load_protocol, validate_snapshot


def _powers_map(powers_list: list[list[Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, amount in powers_list:
        out[str(name)] = out.get(str(name), 0) + int(amount)
    return out


def _enemy_incoming_attack(enemy: dict[str, Any]) -> tuple[int, int, int]:
    """Return (dmg_per_hit_sum, total_hits, total_attack_dmg) for one alive enemy."""
    if int(enemy["hp"]) <= 0:
        return 0, 0, 0
    dmg_sum = 0
    hits_sum = 0
    total = 0
    for intent in enemy.get("intents", []):
        atk = intent.get("attack")
        if atk is not None:
            dmg, hits = int(atk[0]), int(atk[1])
            dmg_sum += dmg
            hits_sum += hits
            total += dmg * hits
    return dmg_sum, hits_sum, total


class CombatEncoder:
    """Encodes a validated combat snapshot into (state_vec, action_feats, action_mask)."""

    def __init__(self, protocol: CombatProtocol | None = None):
        self.protocol = protocol or load_protocol()
        p = self.protocol
        self.num_cards = len(p.card_to_idx)
        self.num_card_types = len(p.card_type_to_idx)
        self.num_powers = len(p.power_to_idx)
        self.num_intents = len(p.intent_to_idx)
        self.num_relics = len(p.relic_to_idx)
        self.max_enemies = p.max_enemies
        self.max_actions = p.max_actions

        self.enemy_slot_dim = 8 + self.num_intents + self.num_powers
        self.state_dim = (
            14
            + self.num_powers
            + self.num_relics
            + 3 * self.num_cards
            + self.max_enemies * self.enemy_slot_dim
        )
        self.action_feat_dim = (
            8 + self.num_cards + self.num_card_types + 10 + 1 + self.num_powers
        )

    def _fill_powers(self, out: np.ndarray, offset: int, powers: dict[str, int]) -> None:
        scale = self.protocol.norm["power_scale"]
        p_map = self.protocol.power_to_idx
        for name, amt in powers.items():
            idx = p_map.get(name, 0)
            out[offset + idx] += float(amt) / scale
        # Clip power features to keep gradients well-behaved on extreme stacks.
        np.clip(out[offset : offset + self.num_powers], -5.0, 5.0, out=out[offset : offset + self.num_powers])

    def estimate_card_effects(
        self,
        card: dict[str, Any],
        player_powers: dict[str, int],
        target_enemy: dict[str, Any] | None,
        target_powers: dict[str, int] | None,
        unblocked_incoming: int,
    ) -> tuple[float, float, float, float, float, float]:
        """Return (est_dmg, est_hp_dmg, is_lethal, est_block, useful_block, applies_vuln)."""
        kind = card["kind"]
        upgraded = int(card.get("upgraded", 0)) > 0
        stats = self.protocol.card_base_stats.get(kind)
        if stats is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        base_dmg = stats["damage_upg"] if upgraded else stats["damage"]
        base_blk = stats["block_upg"] if upgraded else stats["block"]
        base_vuln = stats["vulnerable_upg"] if upgraded else stats["vulnerable"]

        est_dmg = 0.0
        est_hp_dmg = 0.0
        is_lethal = 0.0
        applies_vuln = 0.0

        if base_dmg > 0 and target_enemy is not None and target_powers is not None:
            dmg = float(base_dmg + player_powers.get("Strength", 0))
            if player_powers.get("Weak", 0) > 0:
                dmg = math.floor(dmg * 0.75)
            if player_powers.get("Shrink", 0) > 0:
                dmg = math.floor(dmg * 0.7)
            if target_powers.get("Vulnerable", 0) > 0:
                dmg = math.floor(dmg * 1.5)
            dmg = max(0.0, dmg)
            if target_powers.get("Slippery", 0) > 0 and dmg > 1.0:
                dmg = 1.0
            est_dmg = dmg
            t_block = int(target_enemy["block"])
            t_hp = int(target_enemy["hp"])
            est_hp_dmg = max(0.0, est_dmg - t_block)
            if t_hp > 0 and est_hp_dmg >= t_hp:
                is_lethal = 1.0

        if base_vuln > 0 and target_powers is not None:
            if target_powers.get("Artifact", 0) <= 0:
                applies_vuln = float(base_vuln)

        est_blk = 0.0
        useful_blk = 0.0
        if base_blk > 0:
            blk = float(base_blk + player_powers.get("Dexterity", 0))
            if player_powers.get("Frail", 0) > 0:
                blk = math.floor(blk * 0.75)
            est_blk = max(0.0, blk)
            useful_blk = min(est_blk, float(max(0, unblocked_incoming)))

        return est_dmg, est_hp_dmg, is_lethal, est_blk, useful_blk, applies_vuln

    def encode(
        self, state: dict[str, Any], validate: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode snapshot -> (state_vec, action_feats, action_mask)."""
        if validate:
            validate_snapshot(state, self.protocol)

        n = self.protocol.norm
        p = self.protocol
        player = state["player"]
        player_powers = _powers_map(player.get("powers", []))
        enemies = sorted(state.get("enemies", []), key=lambda e: int(e["id"]))
        enemy_by_id: dict[int, tuple[dict[str, Any], dict[str, int], int]] = {}

        total_incoming = 0
        alive_count = 0
        for e in enemies:
            ep = _powers_map(e.get("powers", []))
            _, _, tot_atk = _enemy_incoming_attack(e)
            if int(e["hp"]) > 0:
                alive_count += 1
                total_incoming += tot_atk
            enemy_by_id[int(e["id"])] = (e, ep, tot_atk)

        # Constrict deals end-of-turn damage to the player.
        total_incoming_with_constrict = total_incoming + max(0, player_powers.get("Constrict", 0))
        player_block = int(player["block"])
        unblocked_incoming = max(0, total_incoming_with_constrict - player_block)

        state_vec = np.zeros(self.state_dim, dtype=np.float32)
        p_hp = float(player["hp"])
        p_max_hp = max(1.0, float(player["max_hp"]))
        energy = float(state["energy"])
        max_energy = float(state.get("max_energy", 3))
        hand = state.get("hand", [])

        state_vec[0] = float(state["round"]) / n["round_scale"]
        state_vec[1] = p_hp / n["hp_scale"]
        state_vec[2] = p_max_hp / n["hp_scale"]
        state_vec[3] = p_hp / p_max_hp
        state_vec[4] = float(player_block) / n["block_scale"]
        state_vec[5] = energy / n["energy_scale"]
        state_vec[6] = max_energy / n["energy_scale"]
        state_vec[7] = float(state["draw_count"]) / n["pile_scale"]
        state_vec[8] = float(state["discard_count"]) / n["pile_scale"]
        state_vec[9] = float(state["exhaust_count"]) / n["pile_scale"]
        state_vec[10] = float(len(hand)) / 10.0
        state_vec[11] = float(alive_count) / float(self.max_enemies)
        state_vec[12] = float(total_incoming_with_constrict) / n["damage_scale"]
        state_vec[13] = float(unblocked_incoming) / n["damage_scale"]

        off = 14
        self._fill_powers(state_vec, off, player_powers)
        off += self.num_powers

        for r in state.get("relics", []):
            state_vec[off + p.relic_to_idx.get(r, 0)] = 1.0
        off += self.num_relics

        for c in hand:
            state_vec[off + p.card_to_idx.get(c["kind"], 0)] += 0.2
        off += self.num_cards

        for c_kind in state.get("draw_pile", []):
            state_vec[off + p.card_to_idx.get(c_kind, 0)] += 0.1
        off += self.num_cards

        for c_kind in state.get("discard_pile", []):
            state_vec[off + p.card_to_idx.get(c_kind, 0)] += 0.1
        off += self.num_cards

        for slot_i, e in enumerate(enemies[: self.max_enemies]):
            base = off + slot_i * self.enemy_slot_dim
            e_hp = float(e["hp"])
            e_max_hp = max(1.0, float(e["max_hp"]))
            alive = 1.0 if e_hp > 0 else 0.0
            dmg_hit, hits, tot_atk = _enemy_incoming_attack(e)
            state_vec[base + 0] = alive
            state_vec[base + 1] = e_hp / n["enemy_hp_scale"]
            state_vec[base + 2] = e_max_hp / n["enemy_hp_scale"]
            state_vec[base + 3] = e_hp / e_max_hp
            state_vec[base + 4] = float(e["block"]) / n["block_scale"]
            state_vec[base + 5] = float(dmg_hit) / n["damage_scale"]
            state_vec[base + 6] = float(hits) / n["hits_scale"]
            state_vec[base + 7] = float(tot_atk) / n["damage_scale"]
            if alive > 0:
                for intent in e.get("intents", []):
                    i_idx = p.intent_to_idx.get(intent["kind"], 0)
                    state_vec[base + 8 + i_idx] = 1.0
            ep = enemy_by_id[int(e["id"])][1]
            self._fill_powers(state_vec, base + 8 + self.num_intents, ep)

        action_feats = np.zeros((self.max_actions, self.action_feat_dim), dtype=np.float32)
        action_mask = np.zeros(self.max_actions, dtype=bool)

        actions = state.get("actions", [])
        for a_idx, act in enumerate(actions):
            action_mask[a_idx] = True
            row = action_feats[a_idx]
            if act["type"] == "end":
                row[0] = 1.0
                row[7] = energy / n["energy_scale"]
                continue

            # PlayCard
            slot = int(act["slot"])
            card = hand[slot]
            cost = float(card["cost"])
            target_id = act.get("target")
            target_entry = enemy_by_id.get(int(target_id)) if target_id is not None else None
            t_enemy = target_entry[0] if target_entry is not None else None
            t_powers = target_entry[1] if target_entry is not None else None
            t_atk = target_entry[2] if target_entry is not None else 0

            row[1] = 1.0
            row[2] = float(slot) / 10.0
            row[3] = cost / n["energy_scale"]
            row[4] = min(2.0, cost / max(1.0, energy))
            row[5] = 1.0 if int(card.get("upgraded", 0)) > 0 else 0.0
            row[6] = 1.0 if t_enemy is not None else 0.0
            row[7] = max(0.0, energy - cost) / n["energy_scale"]

            a_off = 8
            row[a_off + p.card_to_idx.get(card["kind"], 0)] = 1.0
            a_off += self.num_cards
            row[a_off + p.card_type_to_idx.get(card.get("card_type", "__UNKNOWN__"), 0)] = 1.0
            a_off += self.num_card_types

            est_dmg, est_hp_dmg, is_lethal, est_blk, useful_blk, applies_vuln = (
                self.estimate_card_effects(
                    card, player_powers, t_enemy, t_powers, unblocked_incoming
                )
            )
            row[a_off + 0] = est_dmg / n["damage_scale"]
            row[a_off + 1] = est_hp_dmg / n["damage_scale"]
            row[a_off + 2] = is_lethal
            row[a_off + 3] = est_blk / n["block_scale"]
            row[a_off + 4] = useful_blk / n["block_scale"]
            row[a_off + 5] = applies_vuln / 5.0
            if t_enemy is not None and t_powers is not None:
                t_hp = float(t_enemy["hp"])
                t_max = max(1.0, float(t_enemy["max_hp"]))
                row[a_off + 6] = 1.0 if t_atk > 0 else 0.0
                row[a_off + 7] = float(t_atk) / n["damage_scale"]
                row[a_off + 8] = t_hp / t_max
                row[a_off + 9] = t_hp / n["enemy_hp_scale"]
                row[a_off + 10] = float(t_enemy["block"]) / n["block_scale"]
                self._fill_powers(row, a_off + 11, t_powers)

        return state_vec, action_feats, action_mask

    def tensor_spec(self) -> dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "max_actions": self.max_actions,
            "action_feat_dim": self.action_feat_dim,
            "enemy_slot_dim": self.enemy_slot_dim,
        }
