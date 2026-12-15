"""Gymnasium single-combat environment, vectorized workers, and deterministic logging."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Ensure python/combat.py is importable whether called from repo root or python/
_PYTHON_DIR = str(Path(__file__).resolve().parents[1])
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from combat import Combat  # noqa: E402
from .encoder import CombatEncoder  # noqa: E402
from .protocol import CombatProtocol, load_protocol, load_seeds  # noqa: E402


@dataclass
class EpisodeLog:
    seed: int
    encounter: str
    initial_hp: int
    reward_mode: str
    actions: list[int] = field(default_factory=list)
    snapshot_hashes: list[str] = field(default_factory=list)
    status: str = "running"
    truncated: bool = False
    steps: int = 0
    final_hp: int = 0
    hp_loss: int = 0
    total_reward: float = 0.0
    error: str | None = None
    first_anomaly_step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "encounter": self.encounter,
            "initial_hp": self.initial_hp,
            "reward_mode": self.reward_mode,
            "actions": self.actions,
            "snapshot_hashes": self.snapshot_hashes,
            "status": self.status,
            "truncated": self.truncated,
            "steps": self.steps,
            "final_hp": self.final_hp,
            "hp_loss": self.hp_loss,
            "total_reward": self.total_reward,
            "error": self.error,
            "first_anomaly_step": self.first_anomaly_step,
        }


def snapshot_digest(state: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()[:16]


class STS2CombatEnv(gym.Env):
    """Single-combat Gymnasium environment with strict action masking.

    Supports two observation styles:
      - obs_mode="dict" (default): {"state": (state_dim,), "action_feats": (max_actions, action_feat_dim), "action_mask": (max_actions,)}
      - obs_mode="flat" (for SB3 MaskablePPO): flattened float32 vector of state + action_feats, with action_masks() method.
    Reward modes:
      - "sparse": +1 on win, -1 on loss, 0 intermediate, 0 on truncation (bootstrapped via value fn).
      - "hp_penalty": +1 - hp_penalty_coef * (hp_loss / max_hp) on win, -1 on loss, 0 intermediate.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        encounters: list[str] | tuple[str, ...] | None = None,
        seed_min: int = 10000,
        seed_max: int = 1000000,
        reward_mode: str = "sparse",
        hp_penalty_coef: float = 0.5,
        obs_mode: str = "dict",
        protocol: CombatProtocol | None = None,
        max_steps: int | None = None,
        record_trajectory: bool = False,
        rng_seed: int = 0,
    ):
        super().__init__()
        self.protocol = protocol or load_protocol()
        self.encoder = CombatEncoder(self.protocol)
        self.encounters = tuple(encounters) if encounters is not None else self.protocol.seen_encounters
        self.seed_min = int(seed_min)
        self.seed_max = int(seed_max)
        self.reward_mode = reward_mode
        self.hp_penalty_coef = float(hp_penalty_coef)
        self.obs_mode = obs_mode
        self.max_steps = int(max_steps if max_steps is not None else self.protocol.max_steps)
        self.record_trajectory = record_trajectory

        self._rng = random.Random(rng_seed)
        self._engine = Combat()
        self._state: dict[str, Any] | None = None
        self._last_mask = np.zeros(self.encoder.max_actions, dtype=bool)
        self._step_count = 0
        self._initial_hp = 80
        self._initial_max_hp = 80
        self._current_seed = 0
        self._current_encounter = self.encounters[0]
        self._episode_log: EpisodeLog | None = None

        self.action_space = spaces.Discrete(self.encoder.max_actions)
        if obs_mode == "dict":
            self.observation_space = spaces.Dict(
                {
                    "state": spaces.Box(
                        low=-10.0, high=10.0, shape=(self.encoder.state_dim,), dtype=np.float32
                    ),
                    "action_feats": spaces.Box(
                        low=-10.0,
                        high=10.0,
                        shape=(self.encoder.max_actions, self.encoder.action_feat_dim),
                        dtype=np.float32,
                    ),
                    "action_mask": spaces.MultiBinary(self.encoder.max_actions),
                }
            )
        elif obs_mode == "flat":
            flat_dim = self.encoder.state_dim + self.encoder.max_actions * self.encoder.action_feat_dim
            self.observation_space = spaces.Box(
                low=-10.0, high=10.0, shape=(flat_dim,), dtype=np.float32
            )
        else:
            raise ValueError(f"unsupported obs_mode: {obs_mode!r}")

    @property
    def raw_state(self) -> dict[str, Any]:
        assert self._state is not None, "reset() must be called first"
        return self._state

    @property
    def episode_log(self) -> EpisodeLog | None:
        return self._episode_log

    def action_masks(self) -> np.ndarray:
        """Required by sb3_contrib.MaskablePPO."""
        return self._last_mask.copy()

    def _pack_obs(
        self, state_vec: np.ndarray, action_feats: np.ndarray, action_mask: np.ndarray
    ) -> Any:
        if self.obs_mode == "dict":
            return {
                "state": state_vec,
                "action_feats": action_feats,
                "action_mask": action_mask.astype(np.int8),
            }
        return np.concatenate([state_vec, action_feats.reshape(-1)], axis=0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        if "combat_seed" in opts:
            combat_seed = int(opts["combat_seed"])
        elif seed is not None:
            combat_seed = int(seed)
        else:
            combat_seed = self._rng.randrange(self.seed_min, self.seed_max)

        if "encounter" in opts:
            encounter = str(opts["encounter"])
        else:
            encounter = self._rng.choice(self.encounters)

        hp = int(opts.get("hp", 80))
        deck = opts.get("deck", None)
        no_relic = bool(opts.get("no_relic", False))

        self._current_seed = combat_seed
        self._current_encounter = encounter
        self._step_count = 0
        self._state = self._engine.reset(
            combat_seed, encounter, hp=hp, deck=deck, no_relic=no_relic
        )
        self._initial_hp = int(self._state["player"]["hp"])
        self._initial_max_hp = max(1, int(self._state["player"]["max_hp"]))

        state_vec, action_feats, action_mask = self.encoder.encode(self._state, validate=True)
        self._last_mask = action_mask

        if self.record_trajectory:
            self._episode_log = EpisodeLog(
                seed=combat_seed,
                encounter=encounter,
                initial_hp=self._initial_hp,
                reward_mode=self.reward_mode,
                snapshot_hashes=[snapshot_digest(self._state)],
            )
        else:
            self._episode_log = None

        info = {
            "seed": combat_seed,
            "encounter": encounter,
            "snapshot_id": self._state["snapshot_id"],
            "num_actions": int(action_mask.sum()),
            "action_mask": action_mask.copy(),
        }
        return self._pack_obs(state_vec, action_feats, action_mask), info

    def _compute_terminal_reward(self, status: str, final_hp: int) -> float:
        if status == "lost":
            return -1.0
        if status == "won":
            if self.reward_mode == "sparse":
                return 1.0
            if self.reward_mode == "hp_penalty":
                hp_loss = max(0, self._initial_hp - final_hp)
                return 1.0 - self.hp_penalty_coef * (float(hp_loss) / float(self._initial_max_hp))
            raise ValueError(f"unsupported reward_mode: {self.reward_mode!r}")
        return 0.0

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        assert self._state is not None, "reset() must be called before step()"
        a_idx = int(action)
        if a_idx < 0 or a_idx >= self.encoder.max_actions or not self._last_mask[a_idx]:
            raise ValueError(
                f"illegal action {a_idx} (valid count={int(self._last_mask.sum())}, "
                f"seed={self._current_seed}, encounter={self._current_encounter})"
            )

        self._state = self._engine.step(a_idx)
        self._step_count += 1
        status = self._state["status"]
        terminated = status in ("won", "lost")
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        final_hp = int(self._state["player"]["hp"])
        hp_loss = max(0, self._initial_hp - final_hp)
        reward = self._compute_terminal_reward(status, final_hp) if terminated else 0.0

        state_vec, action_feats, action_mask = self.encoder.encode(self._state, validate=True)
        # On terminal states, action_mask is all False; for SB3 MaskablePPO compatibility during
        # auto-reset, keep raw action_mask accurate here.
        self._last_mask = action_mask

        if self._episode_log is not None:
            self._episode_log.actions.append(a_idx)
            self._episode_log.snapshot_hashes.append(snapshot_digest(self._state))
            self._episode_log.steps = self._step_count
            self._episode_log.final_hp = final_hp
            self._episode_log.hp_loss = hp_loss
            self._episode_log.total_reward += reward
            if terminated:
                self._episode_log.status = status
            elif truncated:
                self._episode_log.status = "truncated"
                self._episode_log.truncated = True
                if self._episode_log.first_anomaly_step is None:
                    self._episode_log.first_anomaly_step = self._step_count

        info: dict[str, Any] = {
            "seed": self._current_seed,
            "encounter": self._current_encounter,
            "snapshot_id": self._state["snapshot_id"],
            "status": status,
            "steps": self._step_count,
            "hp": final_hp,
            "hp_loss": hp_loss,
            "action_mask": action_mask.copy(),
        }
        if terminated or truncated:
            info["episode_summary"] = {
                "seed": self._current_seed,
                "encounter": self._current_encounter,
                "status": status if terminated else "truncated",
                "won": status == "won",
                "lost": status == "lost",
                "truncated": truncated,
                "steps": self._step_count,
                "initial_hp": self._initial_hp,
                "final_hp": final_hp,
                "hp_loss": hp_loss,
                "return": reward,
            }

        return self._pack_obs(state_vec, action_feats, action_mask), reward, terminated, truncated, info

    def close(self) -> None:
        if getattr(self, "_engine", None) is not None:
            try:
                self._engine.__exit__(None, None, None)
            except Exception:
                pass
            self._engine = None  # type: ignore[assignment]


class VecCombatEnv:
    """Fast parallel vectorized combat env driving N persistent Rust bridge processes."""

    def __init__(
        self,
        num_envs: int,
        encounters: list[str] | tuple[str, ...],
        seed_min: int = 10000,
        seed_max: int = 1000000,
        reward_mode: str = "sparse",
        hp_penalty_coef: float = 0.5,
        base_rng_seed: int = 0,
        protocol: CombatProtocol | None = None,
    ):
        self.num_envs = int(num_envs)
        self.protocol = protocol or load_protocol()
        self.envs = [
            STS2CombatEnv(
                encounters=encounters,
                seed_min=seed_min,
                seed_max=seed_max,
                reward_mode=reward_mode,
                hp_penalty_coef=hp_penalty_coef,
                obs_mode="dict",
                protocol=self.protocol,
                rng_seed=base_rng_seed * 1009 + i * 37,
            )
            for i in range(self.num_envs)
        ]
        self.encoder = self.envs[0].encoder
        self._pool = ThreadPoolExecutor(max_workers=self.num_envs)

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        results = list(self._pool.map(lambda e: e.reset(), self.envs))
        states = np.stack([r[0]["state"] for r in results], axis=0)
        afeats = np.stack([r[0]["action_feats"] for r in results], axis=0)
        masks = np.stack([r[0]["action_mask"].astype(bool) for r in results], axis=0)
        return states, afeats, masks

    def _step_one(self, pair: tuple[STS2CombatEnv, int]):
        env, act = pair
        obs, reward, terminated, truncated, info = env.step(act)
        terminal_obs = None
        if terminated or truncated:
            # Save true post-step obs for truncation value bootstrapping before auto-reset!
            terminal_obs = (
                obs["state"].copy(),
                obs["action_feats"].copy(),
                obs["action_mask"].astype(bool).copy(),
            )
            obs, _ = env.reset()
        return obs, reward, terminated, truncated, info, terminal_obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
        list[tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    ]:
        results = list(
            self._pool.map(self._step_one, zip(self.envs, [int(a) for a in actions]))
        )
        states = np.stack([r[0]["state"] for r in results], axis=0)
        afeats = np.stack([r[0]["action_feats"] for r in results], axis=0)
        masks = np.stack([r[0]["action_mask"].astype(bool) for r in results], axis=0)
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminateds = np.array([r[2] for r in results], dtype=bool)
        truncateds = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        terminal_obs = [r[5] for r in results]
        return states, afeats, masks, rewards, terminateds, truncateds, infos, terminal_obs

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for env in self.envs:
            env.close()
