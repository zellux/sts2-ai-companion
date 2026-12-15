"""M2 Stage 3: Custom PyTorch PPO + GAE with CandidateActorCritic and vectorized Rust workers."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .encoder import CombatEncoder
from .env import VecCombatEnv
from .eval import evaluate_policy, format_eval_line, save_json
from .model import CandidateActorCritic, TorchPolicyAdapter
from .protocol import ROOT, load_protocol, load_seeds


@dataclass
class PPOConfig:
    seed: int = 0
    reward_mode: str = "sparse"
    hp_penalty_coef: float = 0.5
    total_timesteps: int = 600_000
    num_envs: int = 8
    num_steps: int = 256
    update_epochs: int = 4
    num_minibatches: int = 8
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_end: float = 0.003
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    hidden_dim: int = 128
    action_hidden_dim: int = 64
    eval_every_updates: int = 25


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "unknown"


def save_checkpoint(
    path: Path,
    model: CandidateActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: PPOConfig,
    global_step: int,
    update: int,
    metrics: dict[str, Any],
) -> None:
    """Save full training checkpoint including optimizer, RNG states, config, and code version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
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
            "state_dim": model.state_dim,
            "action_feat_dim": model.action_feat_dim,
            "hidden_dim": model.hidden_dim,
            "action_hidden_dim": model.action_hidden_dim,
        },
    }
    torch.save(payload, path)


def load_model_from_checkpoint(path: Path, device: str = "cpu") -> tuple[CandidateActorCritic, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt["model_arch"]
    model = CandidateActorCritic(
        state_dim=arch["state_dim"],
        action_feat_dim=arch["action_feat_dim"],
        hidden_dim=arch["hidden_dim"],
        action_hidden_dim=arch["action_hidden_dim"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def train_ppo(cfg: PPOConfig, out_dir: Path) -> dict[str, Any]:
    protocol = load_protocol()
    seeds_data = load_seeds()
    train_cfg = seeds_data["train"]
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)

    device = torch.device("cpu")
    encoder = CombatEncoder(protocol)
    model = CandidateActorCritic(
        state_dim=encoder.state_dim,
        action_feat_dim=encoder.action_feat_dim,
        hidden_dim=cfg.hidden_dim,
        action_hidden_dim=cfg.action_hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    vec_env = VecCombatEnv(
        num_envs=cfg.num_envs,
        encounters=train_cfg["encounters"],
        seed_min=train_cfg["seed_min"],
        seed_max=train_cfg["seed_max"],
        reward_mode=cfg.reward_mode,
        hp_penalty_coef=cfg.hp_penalty_coef,
        base_rng_seed=cfg.seed,
        protocol=protocol,
    )

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_timesteps // batch_size

    # Pre-allocated rollout storage
    obs_state = np.zeros((cfg.num_steps, cfg.num_envs, encoder.state_dim), dtype=np.float32)
    obs_afeats = np.zeros(
        (cfg.num_steps, cfg.num_envs, encoder.max_actions, encoder.action_feat_dim), dtype=np.float32
    )
    obs_masks = np.zeros((cfg.num_steps, cfg.num_envs, encoder.max_actions), dtype=bool)
    actions_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.int64)
    logprobs_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    rewards_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    terminateds_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=bool)
    truncateds_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=bool)
    values_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)
    trunc_bootstrap_buf = np.zeros((cfg.num_steps, cfg.num_envs), dtype=np.float32)

    cur_state, cur_afeats, cur_masks = vec_env.reset()
    global_step = 0
    t_start = time.perf_counter()

    best_dev_score = -1e9
    best_ckpt_path = out_dir / "best.pt"
    last_ckpt_path = out_dir / "last.pt"
    history: list[dict[str, Any]] = []
    recent_episodes: list[dict[str, Any]] = []

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            if cfg.anneal_lr:
                optimizer.param_groups[0]["lr"] = max(1e-5, frac * cfg.lr)
            ent_coef_now = cfg.ent_coef_end + frac * (cfg.ent_coef - cfg.ent_coef_end)

            model.eval()
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs
                obs_state[step] = cur_state
                obs_afeats[step] = cur_afeats
                obs_masks[step] = cur_masks

                with torch.no_grad():
                    s_t = torch.from_numpy(cur_state)
                    af_t = torch.from_numpy(cur_afeats)
                    m_t = torch.from_numpy(cur_masks)
                    act_t, lp_t, _, val_t = model.get_action_and_value(s_t, af_t, m_t)

                act_np = act_t.numpy()
                actions_buf[step] = act_np
                logprobs_buf[step] = lp_t.numpy()
                values_buf[step] = val_t.numpy()

                (
                    next_state,
                    next_afeats,
                    next_masks,
                    rewards,
                    terminateds,
                    truncateds,
                    infos,
                    terminal_obs,
                ) = vec_env.step(act_np)

                rewards_buf[step] = rewards
                terminateds_buf[step] = terminateds
                truncateds_buf[step] = truncateds
                trunc_bootstrap_buf[step] = 0.0

                for i in range(cfg.num_envs):
                    if "episode_summary" in infos[i]:
                        recent_episodes.append(infos[i]["episode_summary"])
                    if truncateds[i] and terminal_obs[i] is not None:
                        # Proper truncation bootstrapping using critic on true post-step state!
                        with torch.no_grad():
                            ts = torch.from_numpy(terminal_obs[i][0]).unsqueeze(0)
                            trunc_bootstrap_buf[step, i] = float(model.get_value(ts).item())

                cur_state, cur_afeats, cur_masks = next_state, next_afeats, next_masks

            # Compute GAE(lambda) distinguishing termination (bootstrap=0) vs truncation (bootstrap=V(s_T))
            with torch.no_grad():
                next_value = model.get_value(torch.from_numpy(cur_state)).numpy()

            advantages = np.zeros_like(rewards_buf, dtype=np.float32)
            last_gae = np.zeros(cfg.num_envs, dtype=np.float32)
            for t in reversed(range(cfg.num_steps)):
                if t == cfg.num_steps - 1:
                    next_val_raw = next_value
                else:
                    next_val_raw = values_buf[t + 1]

                done = terminateds_buf[t] | truncateds_buf[t]
                next_nonterminal = (~done).astype(np.float32)
                # For truncated transitions, bootstrap with V(terminal_obs); for terminated, 0.
                bootstrap_val = np.where(
                    truncateds_buf[t],
                    trunc_bootstrap_buf[t],
                    np.where(terminateds_buf[t], 0.0, next_val_raw),
                )
                delta = rewards_buf[t] + cfg.gamma * bootstrap_val - values_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae

            returns = advantages + values_buf

            # Flatten batch
            b_state = torch.from_numpy(obs_state.reshape(-1, encoder.state_dim))
            b_afeats = torch.from_numpy(
                obs_afeats.reshape(-1, encoder.max_actions, encoder.action_feat_dim)
            )
            b_masks = torch.from_numpy(obs_masks.reshape(-1, encoder.max_actions))
            b_actions = torch.from_numpy(actions_buf.reshape(-1))
            b_logprobs = torch.from_numpy(logprobs_buf.reshape(-1))
            b_advantages = torch.from_numpy(advantages.reshape(-1))
            b_returns = torch.from_numpy(returns.reshape(-1))
            b_values = torch.from_numpy(values_buf.reshape(-1))

            # PPO clipped surrogate + value + entropy update
            model.train()
            b_inds = np.arange(batch_size)
            clipfracs = []
            approx_kl = 0.0
            pg_loss_val = 0.0
            v_loss_val = 0.0
            ent_loss_val = 0.0

            for _epoch in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, new_lp, entropy, new_val = model.get_action_and_value(
                        b_state[mb_inds],
                        b_afeats[mb_inds],
                        b_masks[mb_inds],
                        action=b_actions[mb_inds],
                    )
                    logratio = new_lp - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                        clipfracs.append(
                            float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                        )

                    mb_adv = b_advantages[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Clipped value loss
                    v_pred = new_val
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        v_pred - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss_unclipped = (v_pred - b_returns[mb_inds]) ** 2
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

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
            explained_var = float("nan") if var_y < 1e-8 else float(1.0 - np.var(y_true - y_pred) / var_y)

            if update % cfg.eval_every_updates == 0 or update == num_updates:
                elapsed = time.perf_counter() - t_start
                sps = global_step / max(1e-6, elapsed)

                recent = recent_episodes[-200:]
                train_win = float(np.mean([e["won"] for e in recent])) if recent else 0.0
                train_win_hp = [e["hp_loss"] for e in recent if e["won"]]
                train_hp_loss = float(np.mean(train_win_hp)) if train_win_hp else float("nan")

                dev_res = evaluate_policy(
                    TorchPolicyAdapter(model, name=f"ppo_{cfg.reward_mode}_s{cfg.seed}", deterministic=True),
                    "dev",
                    workers=4,
                    seeds_data=seeds_data,
                    protocol=protocol,
                    record_failures=False,
                )

                # Selection metric on dev: primary win_rate, tie-break slightly by lower win HP loss
                dev_score = dev_res.win_rate - (
                    0.001 * dev_res.avg_hp_loss_on_win
                    if not np.isnan(dev_res.avg_hp_loss_on_win)
                    else 0.0
                )
                is_best = dev_score > best_dev_score
                if is_best:
                    best_dev_score = dev_score
                    save_checkpoint(
                        best_ckpt_path,
                        model,
                        optimizer,
                        cfg,
                        global_step,
                        update,
                        {
                            "dev_win_rate": dev_res.win_rate,
                            "dev_avg_hp_loss_on_win": dev_res.avg_hp_loss_on_win,
                            "dev_avg_decisions": dev_res.avg_decisions,
                        },
                    )

                rec = {
                    "update": update,
                    "global_step": global_step,
                    "elapsed_s": elapsed,
                    "sps": sps,
                    "lr": optimizer.param_groups[0]["lr"],
                    "ent_coef": ent_coef_now,
                    "train_win_rate_recent": train_win,
                    "train_hp_loss_on_win_recent": train_hp_loss,
                    "dev_win_rate": dev_res.win_rate,
                    "dev_avg_hp_loss_on_win": dev_res.avg_hp_loss_on_win,
                    "dev_avg_decisions": dev_res.avg_decisions,
                    "dev_truncation_rate": dev_res.truncation_rate,
                    "pg_loss": pg_loss_val,
                    "v_loss": v_loss_val,
                    "entropy": ent_loss_val,
                    "approx_kl": approx_kl,
                    "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
                    "explained_var": explained_var,
                    "is_best": is_best,
                }
                history.append(rec)
                star = " *BEST*" if is_best else ""
                print(
                    f"[{cfg.reward_mode} s={cfg.seed}] upd={update:4d}/{num_updates} "
                    f"step={global_step:7d} sps={sps:5.0f} | "
                    f"dev_win={dev_res.win_rate*100:5.1f}% hp_loss={dev_res.avg_hp_loss_on_win:5.2f} "
                    f"steps={dev_res.avg_decisions:4.1f} | "
                    f"ent={ent_loss_val:.3f} kl={approx_kl:.4f} ev={explained_var:.3f}{star}",
                    flush=True,
                )

        save_checkpoint(
            last_ckpt_path,
            model,
            optimizer,
            cfg,
            global_step,
            num_updates,
            history[-1] if history else {},
        )
    finally:
        vec_env.close()

    # Load best checkpoint (selected strictly on dev!) and evaluate on dev, test, unseen_encounters
    best_model, _ = load_model_from_checkpoint(best_ckpt_path)
    adapter = TorchPolicyAdapter(
        best_model, name=f"ppo_{cfg.reward_mode}_seed{cfg.seed}", deterministic=True
    )
    dev_final = evaluate_policy(adapter, "dev", workers=4, seeds_data=seeds_data, protocol=protocol)
    test_final = evaluate_policy(adapter, "test", workers=4, seeds_data=seeds_data, protocol=protocol)
    unseen_final = evaluate_policy(
        adapter, "unseen_encounters", workers=4, seeds_data=seeds_data, protocol=protocol
    )

    print(format_eval_line(dev_final))
    print(format_eval_line(test_final))
    print(format_eval_line(unseen_final))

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
    ap = argparse.ArgumentParser(description="Train custom PyTorch PPO + GAE on STS2 combats.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward-mode", choices=["sparse", "hp_penalty"], default="sparse")
    ap.add_argument("--hp-penalty-coef", type=float, default=0.5)
    ap.add_argument("--timesteps", type=int, default=600_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--num-steps", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.015)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    cfg = PPOConfig(
        seed=args.seed,
        reward_mode=args.reward_mode,
        hp_penalty_coef=args.hp_penalty_coef,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        lr=args.lr,
        ent_coef=args.ent_coef,
    )
    out_dir = args.out_dir or (ROOT / "experiments" / f"m2_ppo_{cfg.reward_mode}" / f"seed_{cfg.seed}")
    train_ppo(cfg, out_dir)


if __name__ == "__main__":
    main()
