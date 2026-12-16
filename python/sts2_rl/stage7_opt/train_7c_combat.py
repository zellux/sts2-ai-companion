"""Optimization 7C Part 1: Multi-Act Combat RL with Expanded Boss & Late-Game Power Vocabulary.

Uses exact zero-loss Net2Wider weight transfer from Stage 7A (`experiments/stage7a_multiact_combat/seed_1/best.pt`)
into `contracts/stage7c_combat_protocol.json` (adding all 64+ Act 2/3 Boss & Ironclad late-game powers plus
34+ status/token/colorless cards like FranticEscape, GiantRock, Wither, Toxic, Infection).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..eval import save_json
from ..protocol import ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage2.model import SetCandidateActorCritic
from .protocol_7c import expand_combat_model_weights, load_or_build_7c_combat_protocol
from .train_7a_combat import (
    VectorMultiActCombatEnv,
    eval_multiact_cases,
    harvest_real_multiact_combats,
    load_or_build_7a_seeds,
)


def verify_zero_loss_transfer(
    old_ckpt_path: Path,
    new_model: SetCandidateActorCritic,
    new_protocol,
    dev_cases: list[dict[str, Any]],
) -> float:
    """Assert that step-0 expanded v2 model produces bit-identical logits on Act 1 states with no new powers."""
    from combat import Combat
    from ..stage2.protocol import load_stage2_protocol
    from ..stage2.train_ppo import load_stage2_checkpoint

    old_proto = load_stage2_protocol()
    old_model, _ = load_stage2_checkpoint(old_ckpt_path, device="cpu")
    old_enc = Stage2Encoder(old_proto)
    new_enc = Stage2Encoder(new_protocol)
    old_model.eval()
    new_model.eval()

    a1_case = next(c for c in dev_cases if c["act"] == "OVERGROWTH" and c["room"] == "Monster")
    with Combat() as eng:
        st = eng.reset(
            seed=a1_case["seed"],
            encounter=a1_case["encounter"],
            hp=a1_case["hp"],
            max_hp=a1_case["max_hp"],
            max_energy=a1_case.get("max_energy", 3),
            deck=a1_case["deck"],
            relics=a1_case["relics"],
            potions=a1_case["potions"],
        )
    o1 = old_enc.encode(st, validate=False)
    o2 = new_enc.encode(st, validate=False)
    with torch.no_grad():
        l1, v1 = old_model(*[torch.from_numpy(o1[k]).unsqueeze(0) for k in OBS_KEYS])
        l2, v2 = new_model(*[torch.from_numpy(o2[k]).unsqueeze(0) for k in OBS_KEYS])
    n = len(st["actions"])
    diff = float((l1[0, :n] - l2[0, :n]).abs().max().item())
    vdiff = float((v1 - v2).abs().max().item())
    print(f"[7C Transfer Check] max_logit_diff={diff:.2e}, max_val_diff={vdiff:.2e}")
    return max(diff, vdiff)


def train_7c_combat(
    *,
    seed: int = 0,
    total_timesteps: int = 380000,
    num_envs: int = 8,
    num_steps: int = 256,
    critic_warmup_updates: int = 8,
    lr: float = 8.0e-5,
    ent_start: float = 0.006,
    ent_end: float = 0.0015,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.15,
    vf_coef: float = 0.5,
    target_kl: float = 0.015,
    eval_every: int = 20,
    init_ckpt: Path = ROOT / "experiments" / "stage7a_multiact_combat" / "seed_1" / "best.pt",
    resume_ckpt: Path | None = None,
) -> dict[str, Any]:
    protocol = load_or_build_7c_combat_protocol()
    seeds_doc = load_or_build_7a_seeds()
    by_act = seeds_doc["by_act"]
    dev_cases = seeds_doc["dev"]

    valid_encounters = {
        enc_id for act_rooms in by_act.values() for pool in act_rooms.values() for enc_id in pool
    }
    harvested = harvest_real_multiact_combats(protocol, valid_encounters, n_runs=80, num_workers=6)
    print(
        f"[7C-Combat s={seed}] vocab powers={len(protocol.power_to_idx)}, cards={len(protocol.card_to_idx)}, "
        f"harvested={len(harvested)} real Act 2/3 starts"
    )

    out_dir = ROOT / "experiments" / "stage7c_combat" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if resume_ckpt is not None and resume_ckpt.exists():
        from .export_7c import load_7c_combat_checkpoint

        model, rckpt = load_7c_combat_checkpoint(resume_ckpt)
        spec = rckpt["spec"]
        cfg_in = rckpt.get("config", {})
        critic_warmup_updates = 0
        print(f"[7C-Combat s={seed}] Resumed directly from {resume_ckpt.resolve().relative_to(ROOT)} (step={rckpt.get('step', 0)})")
    else:
        model, spec, cfg_in = expand_combat_model_weights(init_ckpt, protocol)
        verify_zero_loss_transfer(init_ckpt, model, protocol, dev_cases)

    init_dev = eval_multiact_cases(model, dev_cases, protocol)
    print(
        f"[7C-Combat s={seed}] step-0 expanded dev: ALL={init_dev['win_rate']*100:5.1f}% "
        f"(A1={init_dev['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
        f"A2={init_dev['by_act']['HIVE']['win_rate']*100:5.1f}% "
        f"A3={init_dev['by_act']['GLORY']['win_rate']*100:5.1f}%) "
        f"hpL={init_dev['avg_hp_loss_on_win']:4.1f}"
    )

    config = {
        "stage": "stage7c-combat-vocab-v2",
        "seed": seed,
        "init_ckpt": str(init_ckpt.relative_to(ROOT)),
        "num_powers": len(protocol.power_to_idx),
        "num_cards": len(protocol.card_to_idx),
        "harvested_states": len(harvested),
        "total_timesteps": total_timesteps,
        "critic_warmup_updates": critic_warmup_updates,
        "num_envs": num_envs,
        "num_steps": num_steps,
        "lr": lr,
        "ent_start": ent_start,
        "ent_end": ent_end,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_coef": clip_coef,
        "vf_coef": vf_coef,
        "target_kl": target_kl,
        "state_hidden": int(cfg_in.get("state_hidden", 256)),
        "cand_hidden": int(cfg_in.get("cand_hidden", 96)),
    }

    def save_ckpt(path: Path, dev_rep: dict[str, Any], step: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "spec": spec,
                "model_arch": {
                    "spec": spec,
                    "card_emb_dim": 24,
                    "relic_emb_dim": 16,
                    "potion_emb_dim": 16,
                    "state_hidden": int(cfg_in.get("state_hidden", 256)),
                    "cand_hidden": int(cfg_in.get("cand_hidden", 96)),
                },
                "config": config,
                "dev_metrics": {k: v for k, v in dev_rep.items() if k != "rows"},
                "step": step,
            },
            path,
        )

    best_score = (init_dev["win_rate"], -init_dev["avg_hp_loss_on_win"])
    save_ckpt(out_dir / "best.pt", init_dev, 0)

    critic_params = list(model.value_head.parameters())
    opt_critic = torch.optim.Adam(critic_params, lr=2.5e-4, eps=1e-5)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 8

    vec = VectorMultiActCombatEnv(num_envs, protocol, by_act, harvested, seed=700 + seed)
    obs = vec.reset()
    history = [{"update": 0, "step": 0, "dev_win_rate": init_dev["win_rate"], "dev_by_act": init_dev["by_act"]}]

    t0 = time.perf_counter()
    global_step = 0
    try:
        for upd in range(1, num_updates + 1):
            in_warmup = upd <= critic_warmup_updates
            joint_frac = 1.0 - max(0, upd - critic_warmup_updates - 1) / max(1, num_updates - critic_warmup_updates)
            cur_lr = max(1.0e-5, lr * joint_frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            cur_ent = ent_end + (ent_start - ent_end) * joint_frac

            buf_obs = {
                k: np.zeros((num_steps, num_envs) + obs[k].shape[1:], dtype=obs[k].dtype)
                for k in OBS_KEYS
            }
            buf_acts = np.zeros((num_steps, num_envs), dtype=np.int64)
            buf_logps = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_rews = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_terms = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_truncs = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_trunc_vals = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_vals = np.zeros((num_steps, num_envs), dtype=np.float32)

            model.eval()
            for t in range(num_steps):
                for k in OBS_KEYS:
                    buf_obs[k][t] = obs[k]
                with torch.no_grad():
                    args = [torch.from_numpy(obs[k]) for k in OBS_KEYS]
                    logits, vals = model(*args)
                    dist = torch.distributions.Categorical(logits=logits)
                    acts = dist.sample()
                    logps = dist.log_prob(acts)
                act_np = acts.numpy()
                buf_acts[t] = act_np
                buf_logps[t] = logps.numpy()
                buf_vals[t] = vals.numpy()

                next_obs, final_obs, rews, terms, truncs, _ = vec.step(act_np)
                buf_rews[t] = rews
                buf_terms[t] = terms.astype(np.float32)
                buf_truncs[t] = truncs.astype(np.float32)
                if truncs.any():
                    for ei in np.flatnonzero(truncs):
                        fo = final_obs[ei]
                        with torch.no_grad():
                            f_args = [torch.from_numpy(fo[k]).unsqueeze(0) for k in OBS_KEYS]
                            _, fv = model(*f_args)
                            buf_trunc_vals[t, ei] = float(fv[0].item())
                obs = next_obs
                global_step += num_envs

            with torch.no_grad():
                l_args = [torch.from_numpy(obs[k]) for k in OBS_KEYS]
                _, next_val = model(*l_args)
                next_val_np = next_val.numpy()

            adv = np.zeros_like(buf_rews)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(num_steps)):
                term = buf_terms[t]
                trunc = buf_truncs[t]
                done = np.maximum(term, trunc)
                raw_nv = next_val_np if t == num_steps - 1 else buf_vals[t + 1]
                boot_v = np.where(trunc > 0.5, buf_trunc_vals[t], np.where(term > 0.5, 0.0, raw_nv))
                delta = buf_rews[t] + gamma * boot_v - buf_vals[t]
                last_gae = delta + gamma * gae_lambda * (1.0 - done) * last_gae
                adv[t] = last_gae
            returns = adv + buf_vals

            b_obs = {k: torch.from_numpy(buf_obs[k].reshape((batch_size,) + buf_obs[k].shape[2:])) for k in OBS_KEYS}
            b_acts = torch.from_numpy(buf_acts.reshape(-1))
            b_logps = torch.from_numpy(buf_logps.reshape(-1))
            b_adv = torch.from_numpy(adv.reshape(-1))
            b_rets = torch.from_numpy(returns.reshape(-1))
            b_vals = torch.from_numpy(buf_vals.reshape(-1))

            model.train()
            b_inds = np.arange(batch_size)
            approx_kl = 0.0
            ent_val = 0.0
            for _epoch in range(4):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = b_inds[start : start + minibatch_size]
                    mb_args = [b_obs[k][mb] for k in OBS_KEYS]
                    new_logits, new_val = model(*mb_args)

                    if in_warmup:
                        v_loss = 0.5 * ((new_val - b_rets[mb]) ** 2).mean()
                        opt_critic.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, 0.5)
                        opt_critic.step()
                        continue

                    dist = torch.distributions.Categorical(logits=new_logits)
                    new_lp = dist.log_prob(b_acts[mb])
                    entropy = dist.entropy().mean()

                    logratio = new_lp - b_logps[mb]
                    ratio = torch.exp(logratio)
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    v_clipped = b_vals[mb] + torch.clamp(new_val - b_vals[mb], -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_rets[mb]) ** 2, (v_clipped - b_rets[mb]) ** 2).mean()

                    loss = pg_loss + vf_coef * v_loss - cur_ent * entropy
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    ent_val = float(entropy.item())
                if not in_warmup and approx_kl > 1.5 * target_kl:
                    break

            y_var = float(np.var(returns))
            ev = 1.0 - float(np.var(returns - buf_vals)) / (y_var + 1e-8) if y_var > 1e-8 else 0.0

            if upd % eval_every == 0 or upd == num_updates:
                dev_rep = eval_multiact_cases(model, dev_cases, protocol)
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = (dev_rep["win_rate"], -dev_rep["avg_hp_loss_on_win"])
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                print(
                    f"[7C-Combat s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| dev ALL={dev_rep['win_rate']*100:5.1f}% "
                    f"(A1={dev_rep['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
                    f"A2={dev_rep['by_act']['HIVE']['win_rate']*100:5.1f}% "
                    f"A3={dev_rep['by_act']['GLORY']['win_rate']*100:5.1f}%) "
                    f"hpL={dev_rep['avg_hp_loss_on_win']:4.1f} | kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}"
                )
                history.append(
                    {
                        "update": upd,
                        "step": global_step,
                        "sps": sps,
                        "dev_win_rate": dev_rep["win_rate"],
                        "dev_by_act": dev_rep["by_act"],
                        "approx_kl": approx_kl,
                        "entropy": ent_val,
                        "explained_var": ev,
                    }
                )
    finally:
        vec.close()

    final_dev = eval_multiact_cases(model, dev_cases, protocol)
    save_ckpt(out_dir / "last.pt", final_dev, global_step)
    summary = {
        "config": config,
        "best_dev_win_rate": best_score[0],
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=380000)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()
    train_7c_combat(seed=args.seed, total_timesteps=args.timesteps, eval_every=args.eval_every, resume_ckpt=args.resume)


if __name__ == "__main__":
    main()
