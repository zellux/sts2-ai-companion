"""Vectorized 3-Act Full-Run Environment (Act 1 Overgrowth -> Act 2 Hive -> Act 3 Glory -> Victory)."""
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
from ..stage4.protocol import MACRO_OBS_KEYS
from .protocol import MAX_3ACT_ACTIONS, ThreeActMacroEncoder

FULL_3ACT_PHASES = frozenset({
    "ancient",
    "rewards",
    "map",
    "rest_site",
    "shop",
    "event",
    "card_select",
    "bundles",
})


class ThreeActMacroEnv:
    """Single-worker full 3-Act Macro RL env backed by fast ONNX combat policy."""

    def __init__(
        self,
        *,
        combat_pkg: Path = ROOT / "experiments" / "stage4_combat_package",
        conserve_potions: bool = True,
        seed_offset: int = 0,
        character: str = "Ironclad",
        ascension: int = 0,
        act1: str = "Overgrowth",
        max_total_steps: int = 6000,
    ):
        self.character = character
        self.ascension = ascension
        self.act1 = act1
        self.max_total_steps = max_total_steps
        self.encoder = ThreeActMacroEncoder()
        self.combat_policy = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=conserve_potions)
        self.heuristic_macro = HeuristicMacroPolicy()
        self.engine = Combat()
        self.rng = random.Random(600011 + seed_offset * 9973)

        self.raw_state: dict[str, Any] = {}
        self._last_floor = 0
        self._last_act = 0
        self._steps = 0
        self._same_phase_streak = 0
        self._last_sig: Any = None

    def close(self) -> None:
        self.engine.__exit__(None, None, None)

    def _next_train_seed(self) -> str:
        return f"S6TR{self.rng.randrange(100000)}"

    def _is_rl_decision(self, st: dict[str, Any]) -> bool:
        ph = st["phase"]
        if ph not in FULL_3ACT_PHASES:
            return False
        acts = st.get("actions", [])
        if len(acts) <= 1 or len(acts) > MAX_3ACT_ACTIONS:
            return False
        if ph == "rewards" and not any(a.get("type") == "pick_card" for a in acts):
            return False
        return True

    def _advance(self) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        reward = 0.0
        terminated = False
        truncated = False

        while True:
            st = self.raw_state
            ph = st["phase"]
            cur_act = int(st["act_index"])
            cur_floor = int(st["total_floor"])

            if cur_floor > self._last_floor:
                reward += 0.03 * float(cur_floor - self._last_floor)
                self._last_floor = cur_floor

            # Act clear milestones guide credit assignment smoothly across 51 floors
            if cur_act > self._last_act:
                if self._last_act == 0 and cur_act >= 1:
                    reward += 0.80
                if self._last_act <= 1 and cur_act >= 2:
                    reward += 1.20
                self._last_act = cur_act

            if ph == "victory" or cur_act >= 3:
                hp_r = float(st["hp"]) / max(1.0, float(st["max_hp"]))
                reward += 2.50 + 0.30 * hp_r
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
                cs = st["combat"]
                if not cs.get("actions"):
                    truncated = True
                    break
                self.raw_state = self.engine.run_step(self.combat_policy.act(cs))
                self._steps += 1
                self._same_phase_streak = 0
                self._last_sig = None
                continue

            acts = st.get("actions", [])
            if not acts:
                truncated = True
                break

            sig = (ph, st["act_index"], st["act_floor"], st["hp"], st["gold"], len(st["deck"]), len(acts))
            if sig == self._last_sig:
                self._same_phase_streak += 1
            else:
                self._same_phase_streak = 0
                self._last_sig = sig

            if self._same_phase_streak >= 10:
                reward -= 0.05
                fb = next(
                    (i for i, a in enumerate(acts) if a["type"] in ("proceed", "skip_reward", "confirm_select")),
                    0,
                )
                self.raw_state = self.engine.run_step(fb)
                self._steps += 1
                self._same_phase_streak = 0
                continue

            if self._is_rl_decision(st):
                break

            self.raw_state = self.engine.run_step(self.heuristic_macro.act(st))
            self._steps += 1

        if terminated or truncated:
            sp = self.encoder.tensor_spec()
            dummy = {
                "state_vec": np.zeros(sp["state_dim"], dtype=np.float32),
                "relic_ids": np.zeros(sp["max_relics"], dtype=np.int64),
                "potion_ids": np.zeros(sp["max_potions"], dtype=np.int64),
                "action_card_ids": np.zeros(sp["max_actions"], dtype=np.int64),
                "action_relic_ids": np.zeros(sp["max_actions"], dtype=np.int64),
                "action_potion_ids": np.zeros(sp["max_actions"], dtype=np.int64),
                "action_feats": np.zeros((sp["max_actions"], sp["action_feat_dim"]), dtype=np.float32),
                "action_mask": np.zeros(sp["max_actions"], dtype=bool),
            }
            dummy["action_mask"][0] = True
            info = {
                "victory": bool(self.raw_state["phase"] == "victory" or int(self.raw_state["act_index"]) >= 3),
                "act1_cleared": bool(int(self.raw_state["act_index"]) >= 1 or self.raw_state["phase"] == "victory"),
                "act2_cleared": bool(int(self.raw_state["act_index"]) >= 2 or self.raw_state["phase"] == "victory"),
                "act_index": int(self.raw_state["act_index"]),
                "floor": int(self.raw_state["total_floor"]),
                "deck_size": len(self.raw_state.get("deck", [])),
            }
            return dummy, reward, terminated, truncated, info

        return self.encoder.encode(self.raw_state), reward, False, False, {}

    def reset(self, seed: str | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        for _ in range(16):
            sd = seed or self._next_train_seed()
            self.heuristic_macro.reset_episode()
            self.raw_state = self.engine.run_reset(
                sd, character=self.character, ascension=self.ascension, act1=self.act1
            )
            self._last_floor = int(self.raw_state["total_floor"])
            self._last_act = int(self.raw_state["act_index"])
            self._steps = 0
            self._same_phase_streak = 0
            self._last_sig = None
            obs, _, term, trunc, info = self._advance()
            if not (term or trunc):
                return obs, {"seed": sd}
            if seed is not None:
                return obs, {"seed": sd, **info}
        raise RuntimeError("Failed to reach macro decision in 3-Act env.")

    def step(self, action_idx: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        acts = self.raw_state.get("actions", [])
        chosen = acts[action_idx]
        pen = -0.03 if chosen.get("type") in ("deselect_card", "cancel_select") else 0.0
        self.raw_state = self.engine.run_step(int(action_idx))
        self._steps += 1
        obs, rew, term, trunc, info = self._advance()
        return obs, rew + pen, term, trunc, info


class VectorThreeActEnv:
    def __init__(self, num_envs: int = 8, seed: int = 0):
        self.num_envs = num_envs
        self.envs = [ThreeActMacroEnv(seed_offset=seed * 37 + i) for i in range(num_envs)]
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
