"""Strictly fair Determinized Information-Set Search using sts2-core's Combat::determinize()."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from combat import Combat
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy, _should_mask_monster_potions


@dataclass
class SearchConfig:
    top_b: int = 3               # Number of top policy candidates to expand
    worlds: int = 4              # Number of determinized possible worlds K
    rollout_depth: int = 12      # Max policy rollout plies per branch before Critic V(s) leaf backup
    budget_ms: float = 30.0      # Strict per-decision wall-clock budget (ms)
    conf_thresh: float = 0.90    # Skip search when pure policy Top-1 prob >= conf_thresh
    prior_weight: float = 0.02   # Gentle policy prior tie-breaker
    hp_penalty_coef: float = 0.35
    only_rooms: frozenset[str] | None = None  # e.g. frozenset({"Elite", "Boss"}) for full runs
    search_all_from_act: int | None = None    # e.g. 1 => search all rooms starting in Act 2 (act_index >= 1)
    min_prior: float = 1e-4      # candidates below this policy prior are never expanded
    perfect: bool = False        # diagnostic only: branches keep the true hidden state (no determinization)


class InfosetSearchPolicy:
    """Belief-space lookahead over determinized worlds sampled strictly from visible state."""

    def __init__(
        self,
        engine: Combat,
        *,
        package_dir: Path = ROOT / "experiments" / "stage4_combat_package",
        config: SearchConfig | None = None,
        conserve_potions: bool = False,
        source: str = "combat",
    ):
        self.engine = engine
        self.policy = Stage2OnnxCombatPolicy(package_dir=package_dir, conserve_potions=conserve_potions)
        self.config = config or SearchConfig()
        self.conserve_potions = conserve_potions
        self.source = source

        self._seed_counter = 1
        self._start_hp = 80
        self._act_index = 0
        self.latencies_all_ms: list[float] = []
        self.latencies_search_ms: list[float] = []
        self.total_decisions = 0
        self.search_triggered = 0
        self.override_count = 0
        self.last_override_detail: dict[str, Any] | None = None

    def set_act(self, act_index: int) -> None:
        self._act_index = int(act_index)

    def reset_episode(self, seed: int = 0) -> None:
        self._seed_counter = (abs(int(seed)) * 1009 + 17) & 0xFFFFFFFF
        self._start_hp = 80
        self._act_index = 0
        self.last_override_detail = None

    def _leaf_value(self, snap: dict[str, Any], start_hp: int, critic_val: float | None) -> float:
        st = snap.get("status")
        if st == "won":
            hp = int(snap["player"]["hp"])
            max_hp = max(1, int(snap["player"]["max_hp"]))
            hp_loss = max(0, start_hp - hp)
            return 1.0 - self.config.hp_penalty_coef * (float(hp_loss) / float(max_hp))
        if st == "lost":
            return -1.0
        return float(critic_val) if critic_val is not None else 0.0

    def act(self, combat_state: dict[str, Any]) -> int:
        t0 = time.perf_counter()
        self.total_decisions += 1
        if int(combat_state.get("round", 1)) == 1 and int(combat_state.get("snapshot_id", 0)) == 0:
            self._start_hp = int(combat_state["player"]["hp"])
        start_hp = max(self._start_hp, int(combat_state["player"]["hp"]))

        self.last_search = None
        out = self.policy.infer(combat_state)
        if out is None:
            act_i = self.policy.fallback.act(combat_state, None, self.policy.fallback_rng)
            self.latencies_all_ms.append((time.perf_counter() - t0) * 1000.0)
            return act_i

        _, probs, _ = out
        n_act = len(probs)
        ranked = np.argsort(-probs)
        best_prior = int(ranked[0])
        top1_p = float(probs[best_prior])

        cfg = self.config
        room = combat_state.get("room", "")
        room_allowed = (
            cfg.only_rooms is None
            or room in cfg.only_rooms
            or (cfg.search_all_from_act is not None and self._act_index >= cfg.search_all_from_act)
        )
        should_search = n_act > 1 and top1_p < cfg.conf_thresh and room_allowed
        if not should_search:
            self.latencies_all_ms.append((time.perf_counter() - t0) * 1000.0)
            return best_prior

        # Gather Top-B valid candidates (respecting potion conservation mask if enabled)
        mask_pot = self.conserve_potions and _should_mask_monster_potions(combat_state)
        cands: list[int] = []
        for idx in ranked:
            i = int(idx)
            if mask_pot and combat_state["actions"][i].get("type") == "potion":
                continue
            if probs[i] > cfg.min_prior or not cands:
                cands.append(i)
            if len(cands) >= cfg.top_b:
                break

        if len(cands) <= 1:
            self.latencies_all_ms.append((time.perf_counter() - t0) * 1000.0)
            return best_prior

        self.search_triggered += 1
        self._seed_counter = (self._seed_counter + 97) & 0xFFFFFFFF
        deadline = t0 + (cfg.budget_ms / 1000.0)

        # Fork K determinized worlds × len(cands) branches in Rust via Combat::determinize()
        branches = self.engine.search_init(
            cands,
            worlds=cfg.worlds,
            seed_base=self._seed_counter,
            source=self.source,
            perfect=cfg.perfect,
        )
        total_b = len(branches)
        leaf_scores = np.zeros(total_b, dtype=np.float64)
        resolved = np.zeros(total_b, dtype=bool)
        active_snaps: dict[int, dict[str, Any]] = {}

        for b_idx, snap in enumerate(branches):
            if snap is None:
                leaf_scores[b_idx] = -1.0
                resolved[b_idx] = True
            elif snap.get("status") in ("won", "lost", "unsupported"):
                leaf_scores[b_idx] = self._leaf_value(snap, start_hp, None)
                resolved[b_idx] = True
            else:
                active_snaps[b_idx] = snap

        # Batched rollout up to rollout_depth or wall-clock time budget
        for _ply in range(cfg.rollout_depth):
            if not active_snaps or time.perf_counter() >= deadline:
                break
            encodable_ids = [i for i, s in active_snaps.items() if self.policy._can_encode(s)]
            if not encodable_ids:
                break
            batch_states = [active_snaps[i] for i in encodable_ids]
            _, b_probs, _ = self.policy.infer_batch(batch_states)

            step_actions: list[int | None] = [None] * total_b
            for pos, b_idx in enumerate(encodable_ids):
                st = batch_states[pos]
                n_a = len(st["actions"])
                p_row = b_probs[pos, :n_a]
                if self.conserve_potions and _should_mask_monster_potions(st):
                    p_row = p_row.copy()
                    for ai, a_obj in enumerate(st["actions"]):
                        if a_obj.get("type") == "potion":
                            p_row[ai] = -1.0
                step_actions[b_idx] = int(np.argmax(p_row))

            next_branches = self.engine.search_step(step_actions)
            new_active: dict[int, dict[str, Any]] = {}
            for b_idx in list(active_snaps.keys()):
                ns = next_branches[b_idx]
                if ns is None:
                    resolved[b_idx] = True
                elif ns.get("status") in ("won", "lost", "unsupported"):
                    leaf_scores[b_idx] = self._leaf_value(ns, start_hp, None)
                    resolved[b_idx] = True
                else:
                    new_active[b_idx] = ns
            active_snaps = new_active

        # Evaluate any remaining non-terminal leaf states with Critic V(s) in one batch
        if active_snaps:
            encodable_ids = [i for i, s in active_snaps.items() if self.policy._can_encode(s)]
            if encodable_ids:
                batch_states = [active_snaps[i] for i in encodable_ids]
                _, _, b_vals = self.policy.infer_batch(batch_states)
                for pos, b_idx in enumerate(encodable_ids):
                    leaf_scores[b_idx] = self._leaf_value(active_snaps[b_idx], start_hp, float(b_vals[pos]))
                    resolved[b_idx] = True

        # Aggregate mean value across K determinized worlds for each root candidate
        n_c = len(cands)
        cand_vals = np.zeros(n_c, dtype=np.float64)
        for c_i in range(n_c):
            w_vals = [leaf_scores[w * n_c + c_i] for w in range(cfg.worlds)]
            prior_bonus = cfg.prior_weight * float(np.log(max(1e-6, float(probs[cands[c_i]]))))
            cand_vals[c_i] = float(np.mean(w_vals)) + prior_bonus

        chosen_pos = int(np.argmax(cand_vals))
        chosen = cands[chosen_pos]
        # Read-only record of this search (used as distillation targets in Iteration 9).
        self.last_search = {"cands": list(cands), "cand_vals": cand_vals.tolist(), "chosen": int(chosen),
                            "best_prior": int(best_prior), "probs": probs[:n_act].tolist()}
        if chosen != best_prior:
            self.override_count += 1
            prior_pos = cands.index(best_prior) if best_prior in cands else -1
            self.last_override_detail = {
                "round": int(combat_state.get("round", 0)),
                "encounter": combat_state.get("encounter", ""),
                "room": room,
                "hp": int(combat_state["player"]["hp"]),
                "prior_action": combat_state["actions"][best_prior],
                "prior_prob": float(probs[best_prior]),
                "prior_q": float(cand_vals[prior_pos]) if prior_pos >= 0 else None,
                "chosen_action": combat_state["actions"][chosen],
                "chosen_prob": float(probs[chosen]),
                "chosen_q": float(cand_vals[chosen_pos]),
            }

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies_all_ms.append(dt_ms)
        self.latencies_search_ms.append(dt_ms)
        return chosen

    def stats(self) -> dict[str, Any]:
        arr_all = np.array(self.latencies_all_ms, dtype=np.float64) if self.latencies_all_ms else np.array([0.0])
        arr_s = np.array(self.latencies_search_ms, dtype=np.float64) if self.latencies_search_ms else np.array([0.0])
        return {
            "total_decisions": self.total_decisions,
            "search_triggered": self.search_triggered,
            "trigger_rate": self.search_triggered / max(1, self.total_decisions),
            "override_rate_when_searched": self.override_count / max(1, self.search_triggered),
            "all_p50_ms": float(np.percentile(arr_all, 50)),
            "all_p95_ms": float(np.percentile(arr_all, 95)),
            "all_mean_ms": float(np.mean(arr_all)),
            "all_max_ms": float(np.max(arr_all)),
            "search_p50_ms": float(np.percentile(arr_s, 50)),
            "search_p95_ms": float(np.percentile(arr_s, 95)),
            "search_mean_ms": float(np.mean(arr_s)),
        }
