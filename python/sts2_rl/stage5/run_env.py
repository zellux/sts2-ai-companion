"""Gym-style Act 1 Macro RL Environment with pluggable phase gating & fast ONNX combat backbone."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
from typing import Any

import numpy as np

from combat import Combat
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import MACRO_OBS_KEYS, MAX_MACRO_ACTIONS, MacroEncoder

# Progressive macro tiers (matching roadmap: Rewards -> +Map/Rest -> Full Macro)
MACRO_TIERS: dict[str, frozenset[str]] = {
    "rewards": frozenset({"rewards"}),
    "rewards_map_rest": frozenset({"rewards", "map", "rest_site"}),
    "full_macro": frozenset({
        "ancient",
        "rewards",
        "map",
        "rest_site",
        "shop",
        "event",
        "card_select",
        "bundles",
    }),
}


class Act1MacroEnv:
    """Single-worker Act 1 Macro RL environment.

    Auto-plays all combats with the frozen Stage 4 Champion ONNX combat policy
    (hp_penalty s2 + potion conservation) and auto-plays any out-of-combat phase
    NOT in `rl_phases` with `HeuristicMacroPolicy`. Pauses and yields an encoded
    macro observation whenever the run hits a non-trivial (`len(actions) > 1`)
    decision in `rl_phases`.
    """

    def __init__(
        self,
        rl_phases: frozenset[str],
        *,
        combat_pkg: Path = ROOT / "experiments" / "stage4_combat_package",
        conserve_potions: bool = True,
        seed_offset: int = 0,
        character: str = "Ironclad",
        ascension: int = 0,
        act1: str = "Overgrowth",
        max_total_steps: int = 2200,
    ):
        self.rl_phases = rl_phases
        self.character = character
        self.ascension = ascension
        self.act1 = act1
        self.max_total_steps = max_total_steps
        self.encoder = MacroEncoder()
        self.combat_policy = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=conserve_potions)
        self.heuristic_macro = HeuristicMacroPolicy()
        self.engine = Combat()
        self.rng = random.Random(100003 + seed_offset * 9973)

        self.raw_state: dict[str, Any] = {}
        self._last_floor = 0
        self._steps = 0
        self._same_phase_streak = 0
        self._last_sig: Any = None
        self._episode_counter = 0

    def close(self) -> None:
        self.engine.__exit__(None, None, None)

    def _next_train_seed(self) -> str:
        self._episode_counter += 1
        return f"S4TR{self.rng.randrange(100000)}"

    def _is_rl_decision(self, st: dict[str, Any]) -> bool:
        ph = st["phase"]
        if ph not in self.rl_phases:
            return False
        acts = st.get("actions", [])
        if len(acts) <= 1 or len(acts) > MAX_MACRO_ACTIONS:
            return False
        # Skip trivial rewards screen where only free gold/relic/potion claims + proceed exist
        if ph == "rewards":
            has_card_choice = any(a.get("type") == "pick_card" for a in acts)
            if not has_card_choice:
                return False
        return True

    def _advance_to_next_decision(self) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        reward = 0.0
        terminated = False
        truncated = False

        while True:
            st = self.raw_state
            ph = st["phase"]
            act_idx = int(st["act_index"])
            cur_floor = int(st["total_floor"])

            if cur_floor > self._last_floor:
                reward += 0.03 * float(cur_floor - self._last_floor)
                self._last_floor = cur_floor

            if act_idx >= 1 or ph == "victory":
                hp_ratio = float(st["hp"]) / max(1.0, float(st["max_hp"]))
                reward += 1.50 + 0.25 * hp_ratio
                terminated = True
                break
            if ph == "game_over":
                reward += -1.00
                terminated = True
                break
            if ph == "stopped" or self._steps >= self.max_total_steps:
                truncated = True
                break

            if ph == "combat":
                cstate = st["combat"]
                if not cstate.get("actions"):
                    truncated = True
                    break
                act_i = self.combat_policy.act(cstate)
                self.raw_state = self.engine.run_step(act_i)
                self._steps += 1
                self._same_phase_streak = 0
                self._last_sig = None
                continue

            acts = st.get("actions", [])
            if not acts:
                truncated = True
                break

            sig = (ph, st["act_floor"], st["hp"], st["gold"], len(st["deck"]), len(acts))
            if sig == self._last_sig:
                self._same_phase_streak += 1
            else:
                self._same_phase_streak = 0
                self._last_sig = sig

            if self._same_phase_streak >= 10:
                # Break macro oscillation safely
                reward -= 0.05
                fallback_i = next(
                    (i for i, a in enumerate(acts) if a["type"] in ("proceed", "skip_reward", "confirm_select")),
                    0,
                )
                self.raw_state = self.engine.run_step(fallback_i)
                self._steps += 1
                self._same_phase_streak = 0
                continue

            if self._is_rl_decision(st):
                break

            # Auto-step non-RL phase using HeuristicMacroPolicy
            act_i = self.heuristic_macro.act(st)
            self.raw_state = self.engine.run_step(act_i)
            self._steps += 1

        if terminated or truncated:
            # Return dummy valid obs; caller handles auto-reset on done
            obs = self._dummy_obs()
            info = {
                "cleared": bool(int(self.raw_state["act_index"]) >= 1 or self.raw_state["phase"] == "victory"),
                "floor": int(self.raw_state["total_floor"]),
                "final_hp": int(self.raw_state["hp"]),
                "deck_size": len(self.raw_state.get("deck", [])),
                "relics": len(self.raw_state.get("relics", [])),
            }
            return obs, reward, terminated, truncated, info

        obs = self.encoder.encode(self.raw_state)
        return obs, reward, False, False, {}

    def _dummy_obs(self) -> dict[str, np.ndarray]:
        sp = self.encoder.tensor_spec()
        obs = {
            "state_vec": np.zeros(sp["state_dim"], dtype=np.float32),
            "relic_ids": np.zeros(sp["max_relics"], dtype=np.int64),
            "potion_ids": np.zeros(sp["max_potions"], dtype=np.int64),
            "action_card_ids": np.zeros(sp["max_actions"], dtype=np.int64),
            "action_relic_ids": np.zeros(sp["max_actions"], dtype=np.int64),
            "action_potion_ids": np.zeros(sp["max_actions"], dtype=np.int64),
            "action_feats": np.zeros((sp["max_actions"], sp["action_feat_dim"]), dtype=np.float32),
            "action_mask": np.zeros(sp["max_actions"], dtype=bool),
        }
        obs["action_mask"][0] = True
        return obs

    def reset(self, seed: str | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        for _ in range(16):
            sd = seed or self._next_train_seed()
            self.heuristic_macro.reset_episode()
            self.raw_state = self.engine.run_reset(
                sd, character=self.character, ascension=self.ascension, act1=self.act1
            )
            self._last_floor = int(self.raw_state["total_floor"])
            self._steps = 0
            self._same_phase_streak = 0
            self._last_sig = None
            obs, _, term, trunc, info = self._advance_to_next_decision()
            if not (term or trunc):
                return obs, {"seed": sd}
            if seed is not None:
                return obs, {"seed": sd, "immediate_done": True, **info}
        raise RuntimeError("Failed to reach an RL macro decision after 16 seeds.")

    def step(self, action_idx: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        acts = self.raw_state.get("actions", [])
        chosen = acts[action_idx]
        step_penalty = -0.02 if chosen.get("type") in ("deselect_card", "cancel_select") else 0.0
        self.raw_state = self.engine.run_step(int(action_idx))
        self._steps += 1
        obs, rew, term, trunc, info = self._advance_to_next_decision()
        return obs, rew + step_penalty, term, trunc, info


class VectorMacroEnv:
    """Multi-threaded vectorized Act 1 Macro RL environment (GIL-free Rust + ONNX workers)."""

    def __init__(self, num_envs: int, rl_phases: frozenset[str], seed: int = 0):
        self.num_envs = num_envs
        self.envs = [Act1MacroEnv(rl_phases=rl_phases, seed_offset=seed * 31 + i) for i in range(num_envs)]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self) -> dict[str, np.ndarray]:
        res = list(self.pool.map(lambda e: e.reset()[0], self.envs))
        return {k: np.stack([r[k] for r in res], axis=0) for k in MACRO_OBS_KEYS}

    def step(self, actions: np.ndarray):
        def _one(pair):
            env, a = pair
            obs, rew, term, trunc, info = env.step(int(a))
            if term or trunc:
                next_obs, _ = env.reset()
                return next_obs, rew, term, trunc, info
            return obs, rew, term, trunc, info

        outs = list(self.pool.map(_one, zip(self.envs, actions)))
        batch_obs = {k: np.stack([o[0][k] for o in outs], axis=0) for k in MACRO_OBS_KEYS}
        rews = np.array([o[1] for o in outs], dtype=np.float32)
        terms = np.array([o[2] for o in outs], dtype=bool)
        truncs = np.array([o[3] for o in outs], dtype=bool)
        infos = [o[4] for o in outs]
        return batch_obs, rews, terms, truncs, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.pool.shutdown(wait=True)
