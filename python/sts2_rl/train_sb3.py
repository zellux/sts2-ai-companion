"""M2 Stage 2: sb3_contrib.MaskablePPO reference run on the same training/eval splits."""
from __future__ import annotations

import argparse
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv

from .baselines import BasePolicy
from .env import STS2CombatEnv
from .eval import compare_paired, evaluate_policy, format_eval_line, save_json
from .protocol import ROOT, load_protocol, load_seeds


class SB3MaskablePolicyAdapter(BasePolicy):
    def __init__(self, model: MaskablePPO, name: str = "sb3_maskable_ppo"):
        self.model = model
        self.name = name
        self._lock = threading.Lock()

    def act(
        self,
        raw_state: dict[str, Any],
        state_vec: np.ndarray,
        action_feats: np.ndarray,
        action_mask: np.ndarray,
        rng: random.Random,
    ) -> int:
        obs = np.concatenate([state_vec, action_feats.reshape(-1)], axis=0)
        with self._lock:
            action, _ = self.model.predict(obs, action_masks=action_mask, deterministic=True)
        return int(action)


def _mask_fn(env: STS2CombatEnv) -> np.ndarray:
    return env.action_masks()


def train_sb3_reference(
    total_timesteps: int = 120_000,
    n_envs: int = 4,
    seed: int = 0,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    protocol = load_protocol()
    seeds_data = load_seeds()
    train_cfg = seeds_data["train"]
    out_dir = out_dir or (ROOT / "experiments" / "m2_sb3_ref")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_env(rank: int):
        def _init():
            env = STS2CombatEnv(
                encounters=train_cfg["encounters"],
                seed_min=train_cfg["seed_min"],
                seed_max=train_cfg["seed_max"],
                reward_mode="sparse",
                obs_mode="flat",
                protocol=protocol,
                rng_seed=seed * 100 + rank,
            )
            return ActionMasker(env, _mask_fn)
        return _init

    vec_env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    t0 = time.perf_counter()
    try:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=256,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs={"net_arch": dict(pi=[128, 128], vf=[128, 128])},
            seed=seed,
            verbose=0,
            device="cpu",
        )
        model.learn(total_timesteps=total_timesteps)
        elapsed = time.perf_counter() - t0
        sps = total_timesteps / elapsed
        print(f"SB3 MaskablePPO finished {total_timesteps} steps in {elapsed:.1f}s ({sps:.0f} SPS)")
        model.save(str(out_dir / f"maskable_ppo_seed{seed}"))
    finally:
        vec_env.close()

    adapter = SB3MaskablePolicyAdapter(model, name=f"sb3_maskable_ppo_seed{seed}")
    dev_res = evaluate_policy(adapter, "dev", workers=4, seeds_data=seeds_data, protocol=protocol)
    test_res = evaluate_policy(adapter, "test", workers=4, seeds_data=seeds_data, protocol=protocol)
    unseen_res = evaluate_policy(adapter, "unseen_encounters", workers=4, seeds_data=seeds_data, protocol=protocol)

    print(format_eval_line(dev_res))
    print(format_eval_line(test_res))
    print(format_eval_line(unseen_res))

    save_json(dev_res.to_dict(), out_dir / f"eval_dev_seed{seed}.json")
    save_json(test_res.to_dict(), out_dir / f"eval_test_seed{seed}.json")
    save_json(unseen_res.to_dict(), out_dir / f"eval_unseen_seed{seed}.json")

    summary = {
        "config": {
            "total_timesteps": total_timesteps,
            "n_envs": n_envs,
            "seed": seed,
            "elapsed_s": elapsed,
            "sps": sps,
        },
        "dev": dev_res.to_dict(include_episodes=False),
        "test": test_res.to_dict(include_episodes=False),
        "unseen_encounters": unseen_res.to_dict(include_episodes=False),
    }
    save_json(summary, out_dir / f"summary_seed{seed}.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=120_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train_sb3_reference(total_timesteps=args.timesteps, n_envs=args.n_envs, seed=args.seed)


if __name__ == "__main__":
    main()
