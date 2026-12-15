"""Stage 2 Gymnasium combat environment and multi-process vectorized workers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PYTHON_DIR = str(Path(__file__).resolve().parents[2])
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from combat import Combat  # noqa: E402
from .encoder import Stage2Encoder  # noqa: E402
from .protocol import (  # noqa: E402
    Stage2Protocol,
    load_stage2_protocol,
    load_stage2_seeds,
    sample_act1_loadout,
)

OBS_KEYS = (
    "global_feats",
    "enemy_feats",
    "enemy_mask",
    "hand_card_ids",
    "hand_feats",
    "hand_mask",
    "pile_counts",
    "relic_ids",
    "potion_ids",
    "action_card_ids",
    "action_potion_ids",
    "action_feats",
    "action_mask",
)


class Stage2CombatEnv:
    """Single-combat Stage 2 environment supporting full Ironclad decks, relics, potions, choices, Elites & Bosses."""

    def __init__(
        self,
        protocol: Stage2Protocol | None = None,
        train_cfg: dict[str, Any] | None = None,
        reward_mode: str = "hp_penalty",
        hp_penalty_coef: float = 0.6,
        rng_seed: int = 0,
    ):
        self.protocol = protocol or load_stage2_protocol()
        self.encoder = Stage2Encoder(self.protocol)
        self.train_cfg = train_cfg or load_stage2_seeds()["train"]
        self.reward_mode = reward_mode
        self.hp_penalty_coef = float(hp_penalty_coef)
        self.max_steps = self.protocol.max_steps

        self._rng = random.Random(rng_seed)
        self._engine = Combat()
        self._state: dict[str, Any] | None = None
        self._last_mask = np.zeros(self.encoder.max_actions, dtype=bool)
        self._step_count = 0
        self._decision_steps = 0
        self._potions_used = 0
        self._initial_hp = 80
        self._initial_max_hp = 80
        self._current_seed = 0
        self._current_encounter = ""
        self._current_room = "Monster"

    @property
    def raw_state(self) -> dict[str, Any]:
        assert self._state is not None
        return self._state

    def _sample_train_case(self) -> dict[str, Any]:
        tc = self.train_cfg
        rw = tc["room_weights"]
        room = self._rng.choices(
            ["Monster", "Elite", "Boss"],
            weights=[rw["Monster"], rw["Elite"], rw["Boss"]],
        )[0]
        if room == "Monster":
            enc = self._rng.choice(tc["seen_monsters"])
        elif room == "Elite":
            enc = self._rng.choice(tc["seen_elites"])
        else:
            enc = self._rng.choice(tc["seen_bosses"])
        seed = self._rng.randrange(int(tc["seed_min"]), int(tc["seed_max"]))
        loadout = sample_act1_loadout(self.protocol, enc, self._rng)
        return {"seed": seed, "encounter": enc, **loadout}

    def reset(self, case: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        cfg = case if case is not None else self._sample_train_case()
        self._current_seed = int(cfg["seed"])
        self._current_encounter = str(cfg["encounter"])
        self._current_room = self.protocol.encounter_room.get(self._current_encounter, "Monster")
        self._step_count = 0
        self._decision_steps = 0
        self._potions_used = 0

        self._state = self._engine.reset(
            self._current_seed,
            self._current_encounter,
            hp=int(cfg.get("hp", 80)),
            max_hp=int(cfg.get("max_hp", 80)),
            deck=cfg.get("deck"),
            relics=cfg.get("relics"),
            potions=cfg.get("potions"),
        )
        self._initial_hp = int(self._state["player"]["hp"])
        self._initial_max_hp = max(1, int(self._state["player"]["max_hp"]))
        obs = self.encoder.encode(self._state, validate=True)
        self._last_mask = obs["action_mask"]
        info = {
            "seed": self._current_seed,
            "encounter": self._current_encounter,
            "room": self._current_room,
        }
        return obs, info

    def _terminal_reward(self, status: str, final_hp: int) -> float:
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

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        assert self._state is not None
        a_idx = int(action)
        if a_idx < 0 or a_idx >= self.encoder.max_actions or not self._last_mask[a_idx]:
            raise ValueError(
                f"illegal action {a_idx} (valid={int(self._last_mask.sum())}, "
                f"seed={self._current_seed}, encounter={self._current_encounter})"
            )

        act_type = self._state["actions"][a_idx]["type"]
        if act_type == "potion":
            self._potions_used += 1
        elif act_type in ("choose_pick", "choose_done"):
            self._decision_steps += 1

        self._state = self._engine.step(a_idx)
        self._step_count += 1
        status = self._state["status"]
        terminated = status in ("won", "lost", "unsupported")
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        final_hp = int(self._state["player"]["hp"])
        hp_loss = max(0, self._initial_hp - final_hp)
        reward = self._terminal_reward(status, final_hp) if terminated else 0.0

        obs = self.encoder.encode(self._state, validate=True)
        self._last_mask = obs["action_mask"]

        info: dict[str, Any] = {
            "seed": self._current_seed,
            "encounter": self._current_encounter,
            "room": self._current_room,
            "status": status,
        }
        if terminated or truncated:
            info["episode_summary"] = {
                "seed": self._current_seed,
                "encounter": self._current_encounter,
                "room": self._current_room,
                "status": status if terminated else "truncated",
                "won": status == "won",
                "lost": status == "lost",
                "truncated": truncated,
                "unsupported": status == "unsupported",
                "steps": self._step_count,
                "decision_steps": self._decision_steps,
                "potions_used": self._potions_used,
                "initial_hp": self._initial_hp,
                "final_hp": final_hp,
                "hp_loss": hp_loss,
                "return": reward,
            }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        if getattr(self, "_engine", None) is not None:
            try:
                self._engine.__exit__(None, None, None)
            except Exception:
                pass
            self._engine = None  # type: ignore[assignment]


def stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.stack([o[k] for o in obs_list], axis=0) for k in OBS_KEYS}


class Stage2VecCombatEnv:
    """Parallel vectorized Stage 2 combat environment driving N persistent Rust workers."""

    def __init__(
        self,
        num_envs: int,
        reward_mode: str = "hp_penalty",
        hp_penalty_coef: float = 0.6,
        base_rng_seed: int = 0,
        protocol: Stage2Protocol | None = None,
        train_cfg: dict[str, Any] | None = None,
    ):
        self.num_envs = int(num_envs)
        self.protocol = protocol or load_stage2_protocol()
        self.train_cfg = train_cfg or load_stage2_seeds()["train"]
        self.envs = [
            Stage2CombatEnv(
                protocol=self.protocol,
                train_cfg=self.train_cfg,
                reward_mode=reward_mode,
                hp_penalty_coef=hp_penalty_coef,
                rng_seed=base_rng_seed * 1009 + i * 37,
            )
            for i in range(self.num_envs)
        ]
        self.encoder = self.envs[0].encoder
        self._pool = ThreadPoolExecutor(max_workers=self.num_envs)

    def reset(self) -> dict[str, np.ndarray]:
        obs_list = [r[0] for r in self._pool.map(lambda e: e.reset(), self.envs)]
        return stack_obs(obs_list)

    def _step_one(self, pair: tuple[Stage2CombatEnv, int]):
        env, act = pair
        obs, reward, terminated, truncated, info = env.step(act)
        terminal_obs = None
        if terminated or truncated:
            terminal_obs = {k: v.copy() for k, v in obs.items()}
            obs, _ = env.reset()
        return obs, reward, terminated, truncated, info, terminal_obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
        list[dict[str, np.ndarray] | None],
    ]:
        results = list(
            self._pool.map(self._step_one, zip(self.envs, [int(a) for a in actions]))
        )
        obs_batch = stack_obs([r[0] for r in results])
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminateds = np.array([r[2] for r in results], dtype=bool)
        truncateds = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        terminal_obs = [r[5] for r in results]
        return obs_batch, rewards, terminateds, truncateds, infos, terminal_obs

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for env in self.envs:
            env.close()
