"""Stage 2 baselines: RandomLegal & live-preview-aware Stage2Heuristic (handles potions & choices)."""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from ..encoder import _enemy_incoming_attack, _powers_map


class Stage2BasePolicy:
    name: str = "stage2_base"

    def act(
        self,
        raw_state: dict[str, Any],
        obs: dict[str, np.ndarray],
        rng: random.Random,
    ) -> int:
        raise NotImplementedError


class Stage2RandomPolicy(Stage2BasePolicy):
    name = "stage2_random"

    def act(
        self,
        raw_state: dict[str, Any],
        obs: dict[str, np.ndarray],
        rng: random.Random,
    ) -> int:
        valid = np.flatnonzero(obs["action_mask"])
        return int(valid[rng.randrange(len(valid))])


class Stage2HeuristicPolicy(Stage2BasePolicy):
    """Rule baseline using live engine previews, handling Powers, potions, and Decision prompts."""

    name = "stage2_heuristic"

    def _act_decision(self, raw_state: dict[str, Any]) -> int:
        actions = raw_state["actions"]
        dec = raw_state.get("decision") or {}
        prompt = dec.get("prompt_text", "Own")
        done_idx = None
        picks: list[tuple[float, int]] = []

        for idx, act in enumerate(actions):
            if act["type"] == "choose_done":
                done_idx = idx
                continue
            card = act["card"]
            ctype = card.get("card_type", "")
            kind = card.get("kind", "")
            cost = max(0, int(card.get("cost", 0)))
            upg = int(card.get("upgraded", 0))
            prev = card.get("preview", {})
            dmg = int(prev.get("damage", 0)) * max(1, int(prev.get("repeat", 1)))
            blk = int(prev.get("block", 0))

            if prompt in ("Exhaust", "Discard", "Remove"):
                # Prefer removing Status/Curse > basic Strike/Defend > weak cards
                score = 0.0
                if ctype in ("Status", "Curse"):
                    score = 100.0
                elif kind == "StrikeIronclad":
                    score = 50.0
                elif kind == "DefendIronclad":
                    score = 40.0
                else:
                    score = 20.0 - dmg * 0.5 - blk * 0.5 - (10.0 if ctype == "Power" else 0.0)
                picks.append((score, idx))
            elif prompt in ("UpgradeFromHand", "Upgrade"):
                # Prefer upgrading high-impact unupgraded cards (Bash, Powers, high dmg/blk)
                score = dmg + blk + (15.0 if kind == "Bash" else 0.0) + (12.0 if ctype == "Power" else 0.0)
                score -= upg * 50.0
                picks.append((score, idx))
            else:
                # ChooseACard / Own (e.g. discovery / headbutt / etc.): pick strongest card
                score = dmg + blk + (10.0 if ctype == "Power" else 0.0) - cost * 1.5
                if ctype in ("Status", "Curse"):
                    score = -50.0
                picks.append((score, idx))

        if done_idx is not None and prompt in ("Exhaust", "Discard"):
            # If optional exhaust/discard and no trash card left, stop picking
            if not picks or max(s for s, _ in picks) < 45.0:
                return done_idx

        if picks:
            picks.sort(key=lambda x: x[0], reverse=True)
            return picks[0][1]
        return done_idx if done_idx is not None else 0

    def act(
        self,
        raw_state: dict[str, Any],
        obs: dict[str, np.ndarray],
        rng: random.Random,
    ) -> int:
        if raw_state["status"] == "decision":
            return self._act_decision(raw_state)

        actions = raw_state["actions"]
        hand = raw_state["hand"]
        player = raw_state["player"]
        player_powers = _powers_map(player.get("powers", []))
        player_block = int(player["block"])
        player_hp = int(player["hp"])
        room = raw_state.get("room", "Monster")
        round_num = int(raw_state["round"])

        enemy_by_id: dict[int, tuple[dict[str, Any], dict[str, int], int]] = {}
        total_incoming = 0
        alive_enemies = 0
        for e in raw_state["enemies"]:
            ep = _powers_map(e.get("powers", []))
            _, _, tot_atk = _enemy_incoming_attack(e)
            if int(e["hp"]) > 0:
                alive_enemies += 1
                total_incoming += tot_atk
            enemy_by_id[int(e["id"])] = (e, ep, tot_atk)

        total_incoming += max(0, player_powers.get("Constrict", 0))
        unblocked_incoming = max(0, total_incoming - player_block)

        end_idx = 0
        lethal_list: list[tuple[tuple[float, ...], int]] = []
        power_list: list[tuple[tuple[float, ...], int]] = []
        free_list: list[tuple[tuple[float, ...], int]] = []
        defend_list: list[tuple[tuple[float, ...], int]] = []
        vuln_list: list[tuple[tuple[float, ...], int]] = []
        attack_list: list[tuple[tuple[float, ...], int]] = []
        potion_list: list[tuple[tuple[float, ...], int]] = []

        for idx, act in enumerate(actions):
            atype = act["type"]
            if atype == "end":
                end_idx = idx
                continue
            if atype == "potion":
                # Use potions in Elites/Bosses or when taking heavy damage / low HP
                p_kind = act.get("potion_kind", "")
                t_id = act.get("target")
                t_entry = enemy_by_id.get(int(t_id)) if t_id is not None else None
                t_hp = int(t_entry[0]["hp"]) if t_entry is not None else 50
                t_atk = t_entry[2] if t_entry is not None else 0
                urgent = (
                    room in ("Elite", "Boss")
                    or unblocked_incoming >= 16
                    or player_hp <= 30
                )
                if urgent:
                    # Prefer buff/draw/energy potions on turn 1-2, damage potions on high threat targets
                    prio = 10.0 if round_num <= 2 else 5.0
                    if "Fire" in p_kind or "Explosive" in p_kind:
                        prio += 8.0 if t_hp <= 25 else 4.0
                    potion_list.append(((prio, float(t_atk), -float(t_hp)), idx))
                continue

            # PlayCard
            card = hand[int(act["slot"])]
            ctype = card.get("card_type", "")
            kind = card.get("kind", "")
            cost = max(0, int(card.get("cost", 0)))
            if ctype in ("Status", "Curse"):
                continue  # Don't waste energy on Slimed etc.

            prev = act.get("preview") or card.get("preview", {})
            dmg_single = int(prev.get("damage", 0))
            rep = max(1, int(prev.get("repeat", 1)))
            if card.get("is_x_cost") and dmg_single > 0:
                rep = max(rep, int(raw_state["energy"]))
            total_dmg = dmg_single * rep
            blk = int(prev.get("block", 0))
            draw = int(prev.get("cards", 0))
            e_gain = int(prev.get("energy", 0))
            vuln = int(prev.get("vulnerable", 0))
            hp_self_loss = int(prev.get("hp_loss", 0))

            if hp_self_loss >= player_hp:
                continue  # Never self-kill!

            t_id = act.get("target")
            t_entry = enemy_by_id.get(int(t_id)) if t_id is not None else None
            t_enemy = t_entry[0] if t_entry is not None else None
            t_powers = t_entry[1] if t_entry is not None else None
            t_atk = t_entry[2] if t_entry is not None else 0

            is_aoe = card.get("target_type") == "AllEnemies"
            if t_enemy is not None and t_powers is not None:
                eff_dmg = (
                    1 + dmg_single * max(0, rep - 1)
                    if (t_powers.get("Slippery", 0) > 0 and dmg_single > 1)
                    else total_dmg
                )
                hp_dmg = max(0, eff_dmg - int(t_enemy["block"]))
                is_lethal = int(t_enemy["hp"]) > 0 and hp_dmg >= int(t_enemy["hp"])
                t_hp = int(t_enemy["hp"])
            else:
                eff_dmg = total_dmg * (alive_enemies if is_aoe else 1)
                hp_dmg = eff_dmg
                is_lethal = False
                t_hp = 50

            useful_blk = min(blk, unblocked_incoming)

            if is_lethal:
                lethal_list.append(((float(t_atk), -float(cost), -float(eff_dmg)), idx))
            elif ctype == "Power" and round_num <= 5 and unblocked_incoming < player_hp:
                power_list.append(((-float(cost), float(prev.get("strength", 0))), idx))
            elif cost == 0 and (hp_dmg > 0 or useful_blk > 0 or draw > 0 or e_gain > 0):
                free_list.append(((float(e_gain * 10 + draw * 6 + useful_blk + hp_dmg), float(t_atk)), idx))
            elif useful_blk > 0 and unblocked_incoming > 0:
                # Favor block+attack or block+draw skills
                defend_list.append(((float(useful_blk + hp_dmg * 0.6 + draw * 4), -float(cost)), idx))
            elif vuln > 0 and t_enemy is not None and t_powers is not None:
                if t_powers.get("Artifact", 0) <= 0 and t_powers.get("Vulnerable", 0) <= 0 and t_hp >= 15:
                    vuln_list.append(((float(t_hp), float(t_atk), float(hp_dmg)), idx))
                elif hp_dmg > 0:
                    attack_list.append(((float(hp_dmg) / max(1.0, float(cost)), float(t_atk > 0), -float(t_hp)), idx))
            elif hp_dmg > 0:
                attack_list.append(((float(hp_dmg) / max(1.0, float(cost)), float(t_atk > 0), -float(t_hp)), idx))
            elif draw > 0 or e_gain > 0:
                free_list.append(((float(e_gain * 8 + draw * 5), -float(cost)), idx))

        if lethal_list:
            lethal_list.sort(key=lambda x: x[0], reverse=True)
            return lethal_list[0][1]
        if potion_list and (round_num <= 2 or unblocked_incoming >= 18 or player_hp <= 25):
            potion_list.sort(key=lambda x: x[0], reverse=True)
            return potion_list[0][1]
        if free_list:
            free_list.sort(key=lambda x: x[0], reverse=True)
            return free_list[0][1]
        if power_list and unblocked_incoming <= 15:
            power_list.sort(key=lambda x: x[0], reverse=True)
            return power_list[0][1]
        if defend_list and unblocked_incoming > 0:
            defend_list.sort(key=lambda x: x[0], reverse=True)
            return defend_list[0][1]
        if vuln_list:
            vuln_list.sort(key=lambda x: x[0], reverse=True)
            return vuln_list[0][1]
        if attack_list:
            attack_list.sort(key=lambda x: x[0], reverse=True)
            return attack_list[0][1]
        if power_list:
            power_list.sort(key=lambda x: x[0], reverse=True)
            return power_list[0][1]
        return end_idx
