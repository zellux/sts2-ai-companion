"""Stage 2 PPO + GAE trainer for SetCandidateActorCritic over full Ironclad Act 1 combats."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..eval import save_json
from ..protocol import ROOT
from .encoder import Stage2Encoder
from .env import OBS_KEYS, Stage2VecCombatEnv
from .eval import evaluate_stage2, format_stage2_line
from .model import SetCandidateActorCritic, Stage2TorchPolicyAdapter
from .protocol import load_stage2_protocol, load_stage2_seeds


@dataclass
class Stage2PPOConfig:
    seed: int = 0
    reward_mode: str = "hp_penalty"
    hp_penalty_coef: float = 0.35
    total_timesteps: int = 600_000
    num_envs: int = 8
    num_steps: int = 256
    update_epochs: int = 4
    num_minibatches: int = 8
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.02
    ent_coef_end: float = 0.004
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    state_hidden: int = 256
    cand_hidden: int = 96
    eval_every_updates: int = 25


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def save_stage2_checkpoint(
    path: Path,
    model: SetCandidateActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: Stage2PPOConfig,
    global_step: int,
    update: int,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(cfg),
            "global_step": global_step,
            "update": update,
            "metrics": metrics,
            "git_commit": _git_commit(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
            "model_arch": {
                "spec": model.spec,
                "card_emb_dim": model.card_emb_dim,
                "relic_emb_dim": model.relic_emb_dim,
                "potion_emb_dim": model.potion_emb_dim,
                "state_hidden": model.state_hidden,
                "cand_hidden": model.cand_hidden,
            },
        },
        path,
    )


def load_stage2_checkpoint(
    path: Path, device: str = "cpu"
) -> tuple[SetCandidateActorCritic, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    a = ckpt["model_arch"]
    model = SetCandidateActorCritic(
        spec=a["spec"],
        card_emb_dim=a["card_emb_dim"],
        relic_emb_dim=a["relic_emb_dim"],
        potion_emb_dim=a["potion_emb_dim"],
        state_hidden=a["state_hidden"],
        cand_hidden=a["cand_hidden"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def train_stage2_ppo(cfg: Stage2PPOConfig, out_dir: Path) -> dict[str, Any]:
    protocol = load_stage2_protocol()
    seeds_data = load_stage2_seeds()
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)

    encoder = Stage2Encoder(protocol)
    spec = encoder.tensor_spec()
    model = SetCandidateActorCritic(
        spec=spec,
        state_hidden=cfg.state_hidden,
        cand_hidden=cfg.cand_hidden,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    vec_env = Stage2VecCombatEnv(
        num_envs=cfg.num_envs,
        reward_mode=cfg.reward_mode,
        hp_penalty_coef=cfg.hp_penalty_coef,
        base_rng_seed=cfg.seed,
        protocol=protocol,
        train_cfg=seeds_data["train"],
    )

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_timesteps // batch_size

    cur_obs = vec_env.reset()

    # Allocate rollout buffers matching cur_obs shapes/dtypes
    obs_buf: dict[str, np.ndarray] = {
        k: np.zeros((cfg.num_steps, cfg.num_envs) + cur_obs[k].shape[1:], dtype=cur_obs[k].dtype)
        for k in OBS_KEYS
    }
    actions_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.int64)
    logprobs_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    rewards_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    terminateds_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=bool)
    truncateds_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=bool)
    values_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    trunc_bootstrap_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)

    global_step = 0
    t_start = time.perf_counter()
    best_dev_score = -1e9
    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    history: list[dict[str, Any]] = []

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            if cfg.anneal_lr:
                optimizer.param_groups[0]["lr"] = max(2e-5, frac * cfg.lr)
            ent_coef_now = cfg.ent_coef_end + frac * (cfg.ent_coef - cfg.ent_coef_end)

            model.eval()
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs
                for k in OBS_KEYS:
                    obs_buf[k][step] = cur_obs[k]

                with torch.no_grad():
                    obs_t = {k: torch.from_numpy(cur_obs[k]) for k in OBS_KEYS}
                    act_t, lp_t, _, val_t = model.get_action_and_value(obs_t)

                act_np = act_t.numpy()
                actions_buf[step] = act_np
                logprobs_buf[step] = lp_t.numpy()
                values_buf[step] = val_t.numpy()

                next_obs, rewards, terminateds, truncateds, infos, terminal_obs = vec_env.step(act_np)
                rewards_buf[step] = rewards
                terminateds_buf[step] = terminateds
                truncateds_buf[step] = truncateds
                trunc_bootstrap_buf[step] = 0.0

                for i in range(cfg.num_envs):
                    if truncateds[i] and terminal_obs[i] is not None:
                        with torch.no_grad():
                            to_t = {k: torch.from_numpy(terminal_obs[i][k]).unsqueeze(0) for k in OBS_KEYS}
                            trunc_bootstrap_buf[step, i] = float(model.get_value_dict(to_t).item())

                cur_obs = next_obs

            # GAE(lambda)
            with torch.no_grad():
                next_val = model.get_value_dict(
                    {k: torch.from_numpy(cur_obs[k]) for k in OBS_KEYS}
                ).numpy()

            advantages = np.zeros_like(rewards_buf, dtype=np.float32)
            last_gae = np.zeros(cfg.num_envs, dtype=np.float32)
            for t in reversed(range(cfg.num_steps)):
                next_val_raw = next_val if t == cfg.num_steps - 1 else values_buf[t + 1]
                done = terminateds_buf[t] | truncateds_buf[t]
                next_nonterminal = (~done).astype(np.float32)
                bootstrap_val = np.where(
                    truncateds_buf[t],
                    trunc_bootstrap_buf[t],
                    np.where(terminateds_buf[t], 0.0, next_val_raw),
                )
                delta = rewards_buf[t] + cfg.gamma * bootstrap_val - values_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae

            returns = advantages + values_buf

            # Flatten rollout
            b_obs = {
                k: torch.from_numpy(obs_buf[k].reshape((batch_size,) + obs_buf[k].shape[2:]))
                for k in OBS_KEYS
            }
            b_actions = torch.from_numpy(actions_buf.reshape(-1))
            b_logprobs = torch.from_numpy(logprobs_buf.reshape(-1))
            b_advantages = torch.from_numpy(advantages.reshape(-1))
            b_returns = torch.from_numpy(returns.reshape(-1))
            b_values = torch.from_numpy(values_buf.reshape(-1))

            model.train()
            b_inds = np.arange(batch_size)
            clipfracs: list[float] = []
            approx_kl = 0.0
            pg_loss_val = 0.0
            v_loss_val = 0.0
            ent_loss_val = 0.0

            for _epoch in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = b_inds[start : start + minibatch_size]
                    mb_obs = {k: b_obs[k][mb] for k in OBS_KEYS}
                    _, new_lp, entropy, new_val = model.get_action_and_value(
                        mb_obs, action=b_actions[mb]
                    )
                    logratio = new_lp - b_logprobs[mb]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                        clipfracs.append(
                            float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                        )

                    mb_adv = b_advantages[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                    ).mean()

                    v_clipped = b_values[mb] + torch.clamp(
                        new_val - b_values[mb], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss = 0.5 * torch.max(
                        (new_val - b_returns[mb]) ** 2,
                        (v_clipped - b_returns[mb]) ** 2,
                    ).mean()

                    ent_loss = entropy.mean()
                    loss = pg_loss - ent_coef_now * ent_loss + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    pg_loss_val = float(pg_loss.item())
                    v_loss_val = float(v_loss.item())
                    ent_loss_val = float(ent_loss.item())

                if cfg.target_kl is not None and approx_kl > cfg.target_kl * 1.5:
                    break

            y_pred = values_buf.reshape(-1)
            y_true = returns.reshape(-1)
            var_y = float(np.var(y_true))
            ev = float("nan") if var_y < 1e-8 else float(1.0 - np.var(y_true - y_pred) / var_y)

            if update % cfg.eval_every_updates == 0 or update == num_updates:
                elapsed = time.perf_counter() - t_start
                sps = global_step / max(1e-6, elapsed)
                dev_res = evaluate_stage2(
                    Stage2TorchPolicyAdapter(
                        model, name=f"s2_ppo_{cfg.reward_mode}_s{cfg.seed}", deterministic=True
                    ),
                    "dev",
                    workers=8,
                    seeds_data=seeds_data,
                    protocol=protocol,
                )
                dev_score = dev_res.win_rate - (
                    0.0005 * dev_res.avg_hp_loss_on_win
                    if not np.isnan(dev_res.avg_hp_loss_on_win)
                    else 0.0
                )
                is_best = dev_score > best_dev_score
                if is_best:
                    best_dev_score = dev_score
                    save_stage2_checkpoint(
                        best_ckpt,
                        model,
                        optimizer,
                        cfg,
                        global_step,
                        update,
                        {
                            "dev_win_rate": dev_res.win_rate,
                            "dev_by_room": dev_res.by_room,
                            "dev_avg_hp_loss_on_win": dev_res.avg_hp_loss_on_win,
                        },
                    )

                rm = dev_res.by_room
                rec = {
                    "update": update,
                    "global_step": global_step,
                    "elapsed_s": elapsed,
                    "sps": sps,
                    "dev_win_rate": dev_res.win_rate,
                    "dev_monster_win": rm["Monster"]["win_rate"],
                    "dev_elite_win": rm["Elite"]["win_rate"],
                    "dev_boss_win": rm["Boss"]["win_rate"],
                    "dev_hp_loss_on_win": dev_res.avg_hp_loss_on_win,
                    "dev_potions_used": dev_res.avg_potions_used,
                    "pg_loss": pg_loss_val,
                    "v_loss": v_loss_val,
                    "entropy": ent_loss_val,
                    "approx_kl": approx_kl,
                    "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
                    "explained_var": ev,
                    "is_best": is_best,
                }
                history.append(rec)
                star = " *BEST*" if is_best else ""
                print(
                    f"[S2 {cfg.reward_mode} s={cfg.seed}] upd={update:3d}/{num_updates} "
                    f"step={global_step:7d} sps={sps:4.0f} | "
                    f"dev={dev_res.win_rate*100:5.1f}% "
                    f"(M={rm['Monster']['win_rate']*100:4.1f}% "
                    f"E={rm['Elite']['win_rate']*100:4.1f}% "
                    f"B={rm['Boss']['win_rate']*100:4.1f}%) "
                    f"hp={dev_res.avg_hp_loss_on_win:4.1f} pots={dev_res.avg_potions_used:.2f} | "
                    f"ent={ent_loss_val:.3f} kl={approx_kl:.4f} ev={ev:.3f}{star}",
                    flush=True,
                )

        save_stage2_checkpoint(
            last_ckpt,
            model,
            optimizer,
            cfg,
            global_step,
            num_updates,
            history[-1] if history else {},
        )
    finally:
        vec_env.close()

    # Final evaluation of dev-selected best model
    best_model, _ = load_stage2_checkpoint(best_ckpt)
    adapter = Stage2TorchPolicyAdapter(
        best_model, name=f"s2_ppo_{cfg.reward_mode}_s{cfg.seed}", deterministic=True
    )
    dev_final = evaluate_stage2(adapter, "dev", workers=8, seeds_data=seeds_data, protocol=protocol)
    test_final = evaluate_stage2(adapter, "test", workers=8, seeds_data=seeds_data, protocol=protocol)
    unseen_final = evaluate_stage2(
        adapter, "unseen_encounters", workers=8, seeds_data=seeds_data, protocol=protocol
    )
    print(format_stage2_line(dev_final))
    print(format_stage2_line(test_final))
    print(format_stage2_line(unseen_final))

    save_json(dev_final.to_dict(), out_dir / "eval_dev.json")
    save_json(test_final.to_dict(), out_dir / "eval_test.json")
    save_json(unseen_final.to_dict(), out_dir / "eval_unseen.json")
    summary = {
        "config": asdict(cfg),
        "git_commit": _git_commit(),
        "history": history,
        "best_dev": dev_final.to_dict(include_episodes=False),
        "best_test": test_final.to_dict(include_episodes=False),
        "best_unseen": unseen_final.to_dict(include_episodes=False),
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Stage 2 SetCandidateActorCritic with PPO+GAE.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward-mode", choices=["sparse", "hp_penalty"], default="hp_penalty")
    ap.add_argument("--hp-penalty-coef", type=float, default=0.35)
    ap.add_argument("--timesteps", type=int, default=600_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--num-steps", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    cfg = Stage2PPOConfig(
        seed=args.seed,
        reward_mode=args.reward_mode,
        hp_penalty_coef=args.hp_penalty_coef,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        lr=args.lr,
    )
    out_dir = args.out_dir or (ROOT / "experiments" / f"stage2_ppo_{cfg.reward_mode}" / f"seed_{cfg.seed}")
    train_stage2_ppo(cfg, out_dir)


if __name__ == "__main__":
    main()
