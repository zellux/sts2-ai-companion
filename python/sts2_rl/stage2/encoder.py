"""Stage 2 structured encoder for Embedding + DeepSets/Attention CandidateActorCritic."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..encoder import _enemy_incoming_attack, _powers_map
from .protocol import Stage2Protocol, load_stage2_protocol, validate_stage2_snapshot


def slippery_total(damage, repeat, block, stacks):
    """Damage absorbed by block plus HP loss, before clipping overkill."""
    total = damage * repeat
    if damage <= 1 or stacks <= 0 or block >= total:
        return total
    # Fully blocked hits leave all stacks intact. The first partial hit
    # consumes the remaining block and one stack, then each hit costs one.
    capped = min(stacks, repeat - block // damage)
    return block + capped + damage * (repeat - block // damage - capped)


class Stage2Encoder:
    """Encodes a Stage 2 combat snapshot into structured fixed-shape tensors (ONNX-friendly)."""

    def __init__(self, protocol: Stage2Protocol | None = None, *, per_hit_slippery: bool = False):
        self.per_hit_slippery = per_hit_slippery
        self.protocol = protocol or load_stage2_protocol()
        p = self.protocol
        self.num_cards = len(p.card_to_idx)
        self.num_relics = len(p.relic_to_idx)
        self.num_potions = len(p.potion_to_idx)
        self.num_powers = len(p.power_to_idx)
        self.num_intents = len(p.intent_to_idx)
        self.num_card_types = len(p.card_type_to_idx)
        self.num_target_types = len(p.target_type_to_idx)
        self.target_indices = p.target_type_to_idx.copy()
        self.num_prompts = len(p.prompt_text_to_idx)
        self.num_keywords = len(p.keyword_to_idx)

        self.max_enemies = p.max_enemies
        self.max_hand = p.max_hand
        self.max_relics = p.max_relics
        self.max_potions = p.max_potions
        self.max_actions = p.max_actions

        self.global_dim = 18 + self.num_powers + 4 + self.num_prompts
        self.enemy_dim = 8 + self.num_intents + self.num_powers
        self.hand_feat_dim = 13 + self.num_card_types + self.num_target_types + self.num_keywords
        self.action_feat_dim = (
            5 + 8 + 9 + 4 + self.num_card_types + self.num_target_types + self.num_keywords + 12
        )

    def _fill_powers(self, out: np.ndarray, offset: int, powers: dict[str, int]) -> None:
        scale = self.protocol.norm["power_scale"]
        p_map = self.protocol.power_to_idx
        for name, amt in powers.items():
            idx = p_map.get(name, 0)
            out[offset + idx] += float(amt) / scale
        np.clip(
            out[offset : offset + self.num_powers],
            -5.0,
            5.0,
            out=out[offset : offset + self.num_powers],
        )

    def _fill_card_meta(
        self,
        row: np.ndarray,
        offset: int,
        card: dict[str, Any],
        preview: dict[str, Any],
    ) -> int:
        """Write 13 + card_types + target_types + keywords features starting at offset."""
        p = self.protocol
        n = p.norm
        cost = max(0.0, float(card.get("cost", 0)))
        row[offset + 0] = min(2.0, cost / n["energy_scale"])
        row[offset + 1] = 1.0 if card.get("is_x_cost") else 0.0
        row[offset + 2] = 1.0 if int(card.get("upgraded", 0)) > 0 else 0.0
        row[offset + 3] = 1.0 if card.get("gains_block") else 0.0
        row[offset + 4] = float(preview.get("damage", 0)) / n["damage_scale"]
        row[offset + 5] = float(preview.get("block", 0)) / n["block_scale"]
        row[offset + 6] = float(preview.get("cards", 0)) / 5.0
        row[offset + 7] = float(preview.get("energy", 0)) / n["energy_scale"]
        row[offset + 8] = float(preview.get("repeat", 1)) / n["hits_scale"]
        row[offset + 9] = float(preview.get("hp_loss", 0)) / 20.0
        row[offset + 10] = float(preview.get("vulnerable", 0)) / 5.0
        row[offset + 11] = float(preview.get("weak", 0)) / 5.0
        row[offset + 12] = float(preview.get("strength", 0)) / 5.0
        off = offset + 13
        row[off + p.card_type_to_idx.get(card.get("card_type", "__UNKNOWN__"), 0)] = 1.0
        off += self.num_card_types
        row[off + self.target_indices.get(card.get("target_type", "__UNKNOWN__"), 0)] = 1.0
        off += self.num_target_types
        for kw in card.get("keywords", []):
            k_idx = p.keyword_to_idx.get(kw)
            if k_idx is not None:
                row[off + k_idx] = 1.0
        return off + self.num_keywords

    def encode(self, state: dict[str, Any], validate: bool = True) -> dict[str, np.ndarray]:
        if validate:
            validate_stage2_snapshot(state, self.protocol)

        p = self.protocol
        n = p.norm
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

        total_incoming_all = total_incoming + max(0, player_powers.get("Constrict", 0))
        player_block = int(player["block"])
        unblocked_incoming = max(0, total_incoming_all - player_block)

        # 1. Global features
        global_feats = np.zeros(self.global_dim, dtype=np.float32)
        p_hp = float(player["hp"])
        p_max_hp = max(1.0, float(player["max_hp"]))
        energy = float(state["energy"])
        max_energy = float(state.get("max_energy", 3))
        hand = state.get("hand", [])
        potions = state.get("potions", [])
        room = state.get("room", "Monster")

        global_feats[0] = float(state["round"]) / n["round_scale"]
        global_feats[1] = p_hp / n["hp_scale"]
        global_feats[2] = p_max_hp / n["hp_scale"]
        global_feats[3] = p_hp / p_max_hp
        global_feats[4] = float(player_block) / n["block_scale"]
        global_feats[5] = energy / n["energy_scale"]
        global_feats[6] = max_energy / n["energy_scale"]
        global_feats[7] = float(state["draw_count"]) / n["pile_scale"]
        global_feats[8] = float(state["discard_count"]) / n["pile_scale"]
        global_feats[9] = float(state["exhaust_count"]) / n["pile_scale"]
        global_feats[10] = float(len(hand)) / 10.0
        global_feats[11] = float(alive_count) / float(self.max_enemies)
        global_feats[12] = float(len(potions)) / float(self.max_potions)
        global_feats[13] = float(total_incoming_all) / n["damage_scale"]
        global_feats[14] = float(unblocked_incoming) / n["damage_scale"]
        global_feats[15] = 1.0 if room == "Monster" else 0.0
        global_feats[16] = 1.0 if room == "Elite" else 0.0
        global_feats[17] = 1.0 if room == "Boss" else 0.0

        g_off = 18
        self._fill_powers(global_feats, g_off, player_powers)
        g_off += self.num_powers

        dec = state.get("decision")
        if dec is not None:
            global_feats[g_off + 0] = 1.0
            global_feats[g_off + 1] = float(dec.get("min", 0)) / 5.0
            global_feats[g_off + 2] = float(dec.get("max", 0)) / 5.0
            global_feats[g_off + 3] = float(dec.get("picked_count", 0)) / 5.0
            pt_idx = p.prompt_text_to_idx.get(dec.get("prompt_text", "__NONE__"), 0)
            global_feats[g_off + 4 + pt_idx] = 1.0
        else:
            global_feats[g_off + 4 + 0] = 1.0

        # 2. Enemies set
        enemy_feats = np.zeros((self.max_enemies, self.enemy_dim), dtype=np.float32)
        enemy_mask = np.zeros(self.max_enemies, dtype=bool)
        for slot_i, e in enumerate(enemies[: self.max_enemies]):
            e_hp = float(e["hp"])
            e_max = max(1.0, float(e["max_hp"]))
            alive = e_hp > 0
            enemy_mask[slot_i] = alive
            row = enemy_feats[slot_i]
            dmg_hit, hits, tot_atk = _enemy_incoming_attack(e)
            row[0] = 1.0 if alive else 0.0
            row[1] = e_hp / n["enemy_hp_scale"]
            row[2] = e_max / n["enemy_hp_scale"]
            row[3] = e_hp / e_max
            row[4] = float(e["block"]) / n["block_scale"]
            row[5] = float(dmg_hit) / n["damage_scale"]
            row[6] = float(hits) / n["hits_scale"]
            row[7] = float(tot_atk) / n["damage_scale"]
            if alive:
                for intent in e.get("intents", []):
                    row[8 + p.intent_to_idx.get(intent["kind"], 0)] = 1.0
            ep = enemy_by_id[int(e["id"])][1]
            self._fill_powers(row, 8 + self.num_intents, ep)

        # 3. Hand set (IDs + numeric card metadata)
        hand_card_ids = np.zeros(self.max_hand, dtype=np.int64)
        hand_feats = np.zeros((self.max_hand, self.hand_feat_dim), dtype=np.float32)
        hand_mask = np.zeros(self.max_hand, dtype=bool)
        for h_i, card in enumerate(hand[: self.max_hand]):
            hand_mask[h_i] = True
            hand_card_ids[h_i] = p.card_to_idx.get(card["kind"], 1)
            self._fill_card_meta(hand_feats[h_i], 0, card, card.get("preview", {}))

        # 4. Pile multisets (draw, discard, exhaust) — strictly unordered
        pile_counts = np.zeros((3, self.num_cards), dtype=np.float32)
        for p_i, key in enumerate(("draw_pile", "discard_pile", "exhaust_pile")):
            pile = state.get(key, [])
            if pile:
                inv = 1.0 / max(1.0, float(len(pile)))
                for ck in pile:
                    pile_counts[p_i, p.card_to_idx.get(ck, 1)] += inv

        # 5. Relics & Potions sets
        relic_ids = np.zeros(self.max_relics, dtype=np.int64)
        for r_i, r_name in enumerate(state.get("relics", [])[: self.max_relics]):
            relic_ids[r_i] = p.relic_to_idx.get(r_name, 1)

        potion_ids = np.zeros(self.max_potions, dtype=np.int64)
        for pot_i, pot in enumerate(potions[: self.max_potions]):
            potion_ids[pot_i] = p.potion_to_idx.get(pot["kind"], 1)

        # 6. Candidate actions
        action_card_ids = np.zeros(self.max_actions, dtype=np.int64)
        action_potion_ids = np.zeros(self.max_actions, dtype=np.int64)
        action_feats = np.zeros((self.max_actions, self.action_feat_dim), dtype=np.float32)
        action_mask = np.zeros(self.max_actions, dtype=bool)

        for a_idx, act in enumerate(state.get("actions", [])):
            action_mask[a_idx] = True
            row = action_feats[a_idx]
            atype = act["type"]

            if atype == "end":
                row[2] = 1.0
                row[8] = energy / n["energy_scale"]
                continue

            if atype == "choose_done":
                row[4] = 1.0
                continue

            if atype == "choose_pick":
                row[3] = 1.0
                card = act["card"]
                action_card_ids[a_idx] = p.card_to_idx.get(card["kind"], 1)
                cost = max(0.0, float(card.get("cost", 0)))
                row[6] = min(2.0, cost / n["energy_scale"])
                row[9] = 1.0 if card.get("is_x_cost") else 0.0
                row[10] = 1.0 if int(card.get("upgraded", 0)) > 0 else 0.0
                row[11] = 1.0 if card.get("gains_block") else 0.0
                prev = card.get("preview", {})
                self._fill_preview_and_types(row, card, prev, None, None, 0, unblocked_incoming, energy)
                continue

            if atype == "potion":
                row[1] = 1.0
                row[5] = float(act["slot"]) / float(self.max_potions)
                action_potion_ids[a_idx] = p.potion_to_idx.get(act.get("potion_kind", "__UNKNOWN__"), 1)
                t_id = act.get("target")
                t_entry = enemy_by_id.get(int(t_id)) if t_id is not None else None
                if t_entry is not None:
                    row[12] = 1.0
                    self._fill_target_summary(row, self.action_feat_dim - 12, t_entry[0], t_entry[1], t_entry[2])
                continue

            # atype == "play"
            row[0] = 1.0
            slot = int(act["slot"])
            card = hand[slot]
            action_card_ids[a_idx] = p.card_to_idx.get(card["kind"], 1)
            cost = max(0.0, float(card.get("cost", 0)))
            eff_cost = energy if card.get("is_x_cost") else cost
            t_id = act.get("target")
            t_entry = enemy_by_id.get(int(t_id)) if t_id is not None else None
            t_enemy = t_entry[0] if t_entry is not None else None
            t_powers = t_entry[1] if t_entry is not None else None
            t_atk = t_entry[2] if t_entry is not None else 0

            row[5] = float(slot) / 10.0
            row[6] = min(2.0, eff_cost / n["energy_scale"])
            row[7] = min(2.0, eff_cost / max(1.0, energy))
            row[8] = max(0.0, energy - eff_cost) / n["energy_scale"]
            row[9] = 1.0 if card.get("is_x_cost") else 0.0
            row[10] = 1.0 if int(card.get("upgraded", 0)) > 0 else 0.0
            row[11] = 1.0 if card.get("gains_block") else 0.0
            row[12] = 1.0 if t_enemy is not None else 0.0

            prev = act.get("preview") or card.get("preview", {})
            self._fill_preview_and_types(row, card, prev, t_enemy, t_powers, t_atk, unblocked_incoming, energy)

        return {
            "global_feats": global_feats,
            "enemy_feats": enemy_feats,
            "enemy_mask": enemy_mask,
            "hand_card_ids": hand_card_ids,
            "hand_feats": hand_feats,
            "hand_mask": hand_mask,
            "pile_counts": pile_counts,
            "relic_ids": relic_ids,
            "potion_ids": potion_ids,
            "action_card_ids": action_card_ids,
            "action_potion_ids": action_potion_ids,
            "action_feats": action_feats,
            "action_mask": action_mask,
        }

    def _fill_preview_and_types(
        self,
        row: np.ndarray,
        card: dict[str, Any],
        prev: dict[str, Any],
        t_enemy: dict[str, Any] | None,
        t_powers: dict[str, int] | None,
        t_atk: int,
        unblocked_incoming: int,
        energy: float,
    ) -> None:
        p = self.protocol
        n = p.norm
        dmg = float(prev.get("damage", 0))
        blk = float(prev.get("block", 0))
        rep = max(1.0, float(prev.get("repeat", 1)))
        if card.get("is_x_cost") and dmg > 0:
            rep = max(rep, energy)

        off = 13
        row[off + 0] = dmg / n["damage_scale"]
        row[off + 1] = blk / n["block_scale"]
        row[off + 2] = float(prev.get("cards", 0)) / 5.0
        row[off + 3] = float(prev.get("energy", 0)) / n["energy_scale"]
        row[off + 4] = rep / n["hits_scale"]
        row[off + 5] = float(prev.get("hp_loss", 0)) / 20.0
        row[off + 6] = float(prev.get("vulnerable", 0)) / 5.0
        row[off + 7] = float(prev.get("weak", 0)) / 5.0
        row[off + 8] = float(prev.get("strength", 0)) / 5.0

        # Derived combat semantics using engine preview
        off = 22
        total_dmg = dmg * rep
        if t_enemy is not None and t_powers is not None:
            if self.per_hit_slippery:
                total_dmg = slippery_total(dmg, rep, float(t_enemy["block"]), t_powers.get("Slippery", 0))
            elif t_powers.get("Slippery", 0) > 0 and dmg > 1.0:
                total_dmg = 1.0 + dmg * max(0.0, rep - 1.0)
            t_hp = float(t_enemy["hp"])
            t_blk = float(t_enemy["block"])
            hp_dmg = max(0.0, total_dmg - t_blk)
            is_lethal = 1.0 if (t_hp > 0 and hp_dmg >= t_hp) else 0.0
        else:
            hp_dmg = total_dmg
            is_lethal = 0.0
        useful_blk = min(blk, float(max(0, unblocked_incoming)))
        row[off + 0] = total_dmg / n["damage_scale"]
        row[off + 1] = hp_dmg / n["damage_scale"]
        row[off + 2] = is_lethal
        row[off + 3] = useful_blk / n["block_scale"]

        off = 26
        row[off + p.card_type_to_idx.get(card.get("card_type", "__UNKNOWN__"), 0)] = 1.0
        off += self.num_card_types
        row[off + self.target_indices.get(card.get("target_type", "__UNKNOWN__"), 0)] = 1.0
        off += self.num_target_types
        for kw in card.get("keywords", []):
            k_idx = p.keyword_to_idx.get(kw)
            if k_idx is not None:
                row[off + k_idx] = 1.0
        off += self.num_keywords

        if t_enemy is not None and t_powers is not None:
            self._fill_target_summary(row, off, t_enemy, t_powers, t_atk)

    def _fill_target_summary(
        self,
        row: np.ndarray,
        off: int,
        t_enemy: dict[str, Any],
        t_powers: dict[str, int],
        t_atk: int,
    ) -> None:
        n = self.protocol.norm
        t_hp = float(t_enemy["hp"])
        t_max = max(1.0, float(t_enemy["max_hp"]))
        row[off + 0] = 1.0 if t_hp > 0 else 0.0
        row[off + 1] = t_hp / n["enemy_hp_scale"]
        row[off + 2] = t_hp / t_max
        row[off + 3] = float(t_enemy["block"]) / n["block_scale"]
        row[off + 4] = 1.0 if t_atk > 0 else 0.0
        row[off + 5] = float(t_atk) / n["damage_scale"]
        row[off + 6] = min(5.0, float(t_powers.get("Vulnerable", 0)) / 5.0)
        row[off + 7] = min(5.0, float(t_powers.get("Weak", 0)) / 5.0)
        row[off + 8] = min(5.0, float(t_powers.get("Artifact", 0)) / 5.0)
        row[off + 9] = min(5.0, float(t_powers.get("Slippery", 0)) / 5.0)
        row[off + 10] = 1.0 if t_powers.get("Minion", 0) > 0 else 0.0
        row[off + 11] = max(-5.0, min(5.0, float(t_powers.get("Strength", 0)) / 10.0))

    def tensor_spec(self) -> dict[str, Any]:
        return {
            "global_dim": self.global_dim,
            "max_enemies": self.max_enemies,
            "enemy_dim": self.enemy_dim,
            "max_hand": self.max_hand,
            "hand_feat_dim": self.hand_feat_dim,
            "num_cards": self.num_cards,
            "num_relics": self.num_relics,
            "num_potions": self.num_potions,
            "max_relics": self.max_relics,
            "max_potions": self.max_potions,
            "max_actions": self.max_actions,
            "action_feat_dim": self.action_feat_dim,
        }
