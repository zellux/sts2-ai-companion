"""Transparent rule-based macro policy for out-of-combat STS2 Act 1 / full-run decisions."""
from __future__ import annotations

from typing import Any

# Practical Act 1 Ironclad card desirability heuristic (0..100)
CARD_TIERS: dict[str, float] = {
    # S-tier scaling, draw, energy, AoE & premium defense/attack
    "Offering": 98, "BattleTrance": 95, "Impervious": 94, "Immolate": 94,
    "Feed": 93, "Reaper": 92, "FiendFire": 91, "ShrugItOff": 90,
    "Inflame": 89, "FeelNoPain": 89, "Corruption": 88, "FlameBarrier": 88,
    "Shockwave": 87, "PommelStrike": 86, "Armaments": 85, "PrimalForce": 85,
    "BurningPact": 84, "Bludgeon": 84, "Uppercut": 83, "Whirlwind": 83,
    "DemonForm": 82, "Barricade": 80, "DarkEmbrace": 80,
    # A-tier solid frontload damage / block / utility
    "TwinStrike": 78, "IronWave": 77, "Headbutt": 77, "TrueGrit": 76,
    "Pillage": 76, "MoltenFist": 75, "Hemokinesis": 75, "Anger": 74,
    "Thunderclap": 74, "BodySlam": 73, "SecondWind": 73, "Taunt": 72,
    "BloodWall": 72, "Bully": 72, "Dismantle": 71, "SetupStrike": 71,
    "Inferno": 71, "Bloodletting": 70, "SpotWeakness": 70, "Cinder": 69,
    "Breakthrough": 68, "PerfectedStrike": 68, "SwordBoomerang": 68,
    "Colossus": 67, "Cruelty": 67, "Rage": 66, "Spite": 66, "FightMe": 65,
    "Bash": 65, "InfernalBlade": 64, "EvilEye": 63, "Havoc": 62,
    "Unrelenting": 62, "Tremble": 61, "Rampage": 60, "Juggling": 59,
    # Starter cards
    "DefendIronclad": 30,
    "StrikeIronclad": 20,
}

UPGRADE_BONUS: dict[str, float] = {
    "Bash": 35,
    "Armaments": 32,
    "Inflame": 28,
    "ShrugItOff": 26,
    "PommelStrike": 25,
    "BattleTrance": 25,
    "TrueGrit": 24,
    "FeelNoPain": 24,
    "FlameBarrier": 22,
    "PrimalForce": 28,
    "Bludgeon": 26,
    "Immolate": 26,
    "TwinStrike": 20,
    "IronWave": 18,
}


def card_score(card: dict[str, Any] | None, deck_len: int = 12) -> float:
    if not isinstance(card, dict):
        return 40.0
    kind = card.get("kind", "")
    ctype = card.get("card_type", "")
    if ctype in ("Curse", "Status"):
        return -50.0
    base = CARD_TIERS.get(kind, 58.0 if ctype in ("Attack", "Skill", "Power") else 45.0)
    if int(card.get("upgraded", 0)) > 0:
        base += 12.0
    # Early game wants attacks; slightly penalize huge deck bloat
    if deck_len <= 13 and ctype == "Attack":
        base += 6.0
    return base


class HeuristicMacroPolicy:
    """Deterministic rule-based macro advisor for out-of-combat STS2 decisions."""

    name = "heuristic_macro"

    def __init__(self) -> None:
        self._shop_bought_this_visit = 0

    def reset_episode(self) -> None:
        self._shop_bought_this_visit = 0

    def act(self, run_state: dict[str, Any]) -> int:
        phase = run_state["phase"]
        actions = run_state.get("actions", [])
        if not actions:
            return 0
        if len(actions) == 1:
            return 0

        hp = int(run_state["hp"])
        max_hp = max(1, int(run_state["max_hp"]))
        hp_ratio = hp / max_hp
        gold = int(run_state["gold"])
        floor = int(run_state["act_floor"])
        deck = run_state.get("deck", [])
        deck_len = len(deck)
        potions_held = int(run_state.get("potions_held", 0))
        potion_slots = int(run_state.get("potion_slots", 3))

        if phase == "treasure":
            for i, a in enumerate(actions):
                if a["type"] == "take_relic":
                    return i
            return self._find_proceed(actions)

        if phase == "ancient":
            # Prefer non-curse / high-value Neow relic blessings; avoid cursed/risky picks if obvious
            best_i = 0
            best_s = -1e9
            for i, a in enumerate(actions):
                if a["type"] != "ancient_option":
                    continue
                rk = a.get("relic_kind", "")
                s = 10.0 - 0.1 * i
                if any(k in rk for k in ("NeowsLament", "ScrollBoxes", "GoldenPearl", "SilverCrucible", "NewLeaf", "Pomander")):
                    s += 15.0
                if s > best_s:
                    best_s = s
                    best_i = i
            return best_i

        if phase == "rewards":
            # 1. Always take free gold, relics, and potions (if slot available)
            for i, a in enumerate(actions):
                if a["type"] == "claim_reward" and a.get("reward_kind") in ("gold", "relic", "wax_relic"):
                    return i
            for i, a in enumerate(actions):
                if a["type"] == "claim_reward" and a.get("reward_kind") == "potion" and potions_held < potion_slots:
                    return i
            # 2. Evaluate card rewards vs skip threshold (grows stricter as deck grows)
            skip_thresh = 52.0 if deck_len < 15 else (68.0 if deck_len < 20 else 80.0)
            best_card_i = None
            best_card_s = -1e9
            for i, a in enumerate(actions):
                if a["type"] == "pick_card":
                    s = card_score(a.get("card"), deck_len)
                    # Mild penalty for already having >=2 copies
                    ck = (a.get("card") or {}).get("kind", "")
                    copies = sum(1 for dc in deck if dc.get("kind") == ck)
                    s -= 8.0 * max(0, copies - 1)
                    if s > best_card_s:
                        best_card_s = s
                        best_card_i = i
            if best_card_i is not None and best_card_s >= skip_thresh:
                return best_card_i
            # Otherwise skip card reward or proceed
            for i, a in enumerate(actions):
                if a["type"] == "skip_reward":
                    return i
            return self._find_proceed(actions)

        if phase == "map":
            best_i = 0
            best_s = -1e9
            for i, a in enumerate(actions):
                if a["type"] != "choose_node":
                    continue
                pt = a.get("point_type", "")
                la = a.get("lookahead", {})
                s = 0.0
                if pt == "RestSite":
                    s = 50.0 if hp_ratio < 0.62 else 22.0
                elif pt == "Treasure":
                    s = 45.0
                elif pt == "Elite":
                    # Take elites when healthy for relics, avoid when low HP
                    if hp_ratio >= 0.70 and deck_len >= 12:
                        s = 38.0
                    elif hp_ratio >= 0.55:
                        s = 12.0
                    else:
                        s = -40.0
                elif pt == "Shop":
                    s = 32.0 if gold >= 150 else 5.0
                elif pt == "Monster":
                    s = 24.0 if deck_len < 15 else 14.0
                elif pt == "Unknown":
                    s = 20.0
                elif pt == "Boss":
                    s = 100.0
                # Lookahead bonus
                if hp_ratio < 0.65:
                    s += 6.0 * float(la.get("rests_4", 0)) - 8.0 * float(la.get("elites_4", 0))
                else:
                    s += 4.0 * float(la.get("elites_4", 0)) + 3.0 * float(la.get("rests_4", 0))
                if s > best_s:
                    best_s = s
                    best_i = i
            return best_i

        if phase == "rest_site":
            need_heal = hp_ratio < 0.60 or (floor >= 13 and hp_ratio < 0.75)
            heal_i = next((i for i, a in enumerate(actions) if a["type"] == "rest_option" and a.get("kind") == "HEAL"), None)
            smith_i = next((i for i, a in enumerate(actions) if a["type"] == "rest_option" and a.get("kind") == "SMITH"), None)
            lift_i = next((i for i, a in enumerate(actions) if a["type"] == "rest_option" and a.get("kind") == "LIFT"), None)
            dig_i = next((i for i, a in enumerate(actions) if a["type"] == "rest_option" and a.get("kind") == "DIG"), None)
            if need_heal and heal_i is not None:
                return heal_i
            if dig_i is not None:
                return dig_i
            if lift_i is not None:
                return lift_i
            if smith_i is not None:
                return smith_i
            if heal_i is not None:
                return heal_i
            return self._find_proceed(actions)

        if phase == "shop":
            # 1. Remove Strike / Curse if affordable and we still have Strikes/Curses
            has_removable = any(
                c.get("kind") == "StrikeIronclad" or c.get("card_type") == "Curse"
                for c in deck
            )
            for i, a in enumerate(actions):
                if a["type"] == "remove_card" and has_removable and int(a.get("price", 999)) <= gold:
                    return i
            # 2. Buy affordable relic if price <= gold
            best_rel_i = None
            best_rel_p = 9999
            for i, a in enumerate(actions):
                if a["type"] == "buy_relic" and int(a.get("price", 999)) <= gold:
                    if int(a["price"]) < best_rel_p:
                        best_rel_p = int(a["price"])
                        best_rel_i = i
            if best_rel_i is not None:
                return best_rel_i
            # 3. Buy S-tier card if affordable
            best_c_i = None
            best_c_s = 76.0
            for i, a in enumerate(actions):
                if a["type"] == "buy_card" and int(a.get("price", 999)) <= gold:
                    sc = card_score(a.get("card"), deck_len) + (8.0 if a.get("on_sale") else 0.0)
                    if sc > best_c_s:
                        best_c_s = sc
                        best_c_i = i
            if best_c_i is not None:
                return best_c_i
            # 4. Buy cheap potion if belt has room and Boss is approaching
            if potions_held < potion_slots and floor >= 10:
                for i, a in enumerate(actions):
                    if a["type"] == "buy_potion" and int(a.get("price", 999)) <= min(gold, 65):
                        return i
            return self._find_proceed(actions)

        if phase == "card_select":
            # Confirm immediately if allowed and already valid for optional screens
            # Otherwise pick best card according to purpose
            select_acts = [(i, a) for i, a in enumerate(actions) if a["type"] == "select_card"]
            if select_acts:
                purpose = select_acts[0][1].get("purpose", "other")
                if purpose in ("remove", "transform"):
                    # Remove worst card (Curse > Strike > Defend > lowest tier)
                    best_i = min(
                        select_acts,
                        key=lambda pair: card_score(pair[1].get("card"), deck_len),
                    )[0]
                    return best_i
                elif purpose == "upgrade":
                    def upg_val(a: dict[str, Any]) -> float:
                        c = a.get("card") or {}
                        k = c.get("kind", "")
                        return card_score(c, deck_len) + UPGRADE_BONUS.get(k, 0.0)
                    best_i = max(select_acts, key=lambda pair: upg_val(pair[1]))[0]
                    return best_i
                else:
                    best_i = max(select_acts, key=lambda pair: card_score(pair[1].get("card"), deck_len))[0]
                    return best_i
            for i, a in enumerate(actions):
                if a["type"] == "confirm_select":
                    return i
            return 0

        if phase == "bundles":
            best_i = 0
            best_s = -1e9
            for i, a in enumerate(actions):
                cards = a.get("cards", [])
                sc = sum(card_score(c, deck_len) for c in cards) / max(1, len(cards))
                if sc > best_s:
                    best_s = sc
                    best_i = i
            return best_i

        if phase == "event":
            # Prefer safe options when low HP (avoid last-resort HP-drain options if clearly tagged)
            ev_opts = [(i, a) for i, a in enumerate(actions) if a["type"] == "event_option"]
            if ev_opts:
                if hp_ratio < 0.40:
                    for i, a in ev_opts:
                        tk = (a.get("text_key", "") + " " + a.get("tag", "")).lower()
                        if any(w in tk for w in ("leave", "decline", "skip", "heal", "rest", "proceed", "walk")):
                            return i
                return ev_opts[0][0]
            return self._find_proceed(actions)

        return self._find_proceed(actions)

    @staticmethod
    def _find_proceed(actions: list[dict[str, Any]]) -> int:
        for i, a in enumerate(actions):
            if a.get("type") == "proceed":
                return i
        return 0
