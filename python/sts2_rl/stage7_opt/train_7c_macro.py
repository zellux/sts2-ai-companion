"""Optimization 7C Part 2: Semantic `?` Event 3-Act Macro RL Trainer.

Upgrades ThreeActMacroEncoder -> SemanticThreeActMacroEncoder (`event_id` signed hash +
`(event_id, tag, text_key)` option hash + 12 semantic event flags) and trains 3-Act Macro PPO
backed by our newly trained Stage 7C Combat v2 ONNX policy.
Supports exact Net2Wider warm-start from Stage 6 Macro (`--init-ckpt`) or training from scratch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage5.model import MacroCandidateActorCritic
from ..stage6.protocol import MAX_3ACT_ACTIONS, load_stage6_seeds
from ..stage6.run_env import FULL_3ACT_PHASES, ThreeActMacroEnv
from .protocol_7c import SemanticThreeActMacroEncoder, expand_macro_model_weights


class SemanticThreeActRLMacroPolicy:
    """PyTorch wrapper for SemanticThreeActMacroEncoder + MacroCandidateActorCritic."""

    def __init__(self, model: MacroCandidateActorCritic, greedy: bool = True):
        self.model = model
        self.greedy = greedy
        self.encoder = SemanticThreeActMacroEncoder()
        self.heuristic = HeuristicMacroPolicy()

    def reset_episode(self) -> None:
        self.heuristic.reset_episode()

    def act(self, run_state: dict[str, Any]) -> int:
        ph = run_state["phase"]
        acts = run_state.get("actions", [])
        if (
            ph not in FULL_3ACT_PHASES
            or len(acts) <= 1
            or len(acts) > MAX_3ACT_ACTIONS
            or (ph == "rewards" and not any(a.get("type") == "pick_card" for a in acts))
        ):
            return self.heuristic.act(run_state)
        obs = self.encoder.encode(run_state)
        with torch.no_grad():
            batch = {k: torch.from_numpy(obs[k]).unsqueeze(0) for k in MACRO_OBS_KEYS}
            logits, _ = self.model.forward_dict(batch)
            if self.greedy:
                return int(torch.argmax(logits[0]).item())
            probs = torch.softmax(logits[0], dim=-1)
            return int(torch.multinomial(probs, 1).item())


class Semantic7COnnxMacroPolicy:
    """Fast CPU ONNX wrapper for Stage 7C Semantic 3-Act Macro policy."""

    def __init__(self, package_dir: Path = ROOT / "experiments" / "stage7c_macro_package"):
        self.encoder = SemanticThreeActMacroEncoder()
        self.heuristic = HeuristicMacroPolicy()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(package_dir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def reset_episode(self) -> None:
        self.heuristic.reset_episode()

    def act(self, run_state: dict[str, Any]) -> int:
        ph = run_state["phase"]
        acts = run_state.get("actions", [])
        if (
            ph not in FULL_3ACT_PHASES
            or len(acts) <= 1
            or len(acts) > MAX_3ACT_ACTIONS
            or (ph == "rewards" and not any(a.get("type") == "pick_card" for a in acts))
        ):
            return self.heuristic.act(run_state)
        obs = self.encoder.encode(run_state)
        feed = {k: obs[k][None, :] for k in MACRO_OBS_KEYS}
        logits, _, _ = self.session.run(None, feed)
        return int(np.argmax(logits[0][: len(acts)]))


class SemanticThreeActMacroEnv(ThreeActMacroEnv):
    """3-Act Macro Env using SemanticThreeActMacroEncoder & pluggable Combat ONNX package."""

    def __init__(self, *, combat_pkg: Path, conserve_potions: bool = True, seed_offset: int = 0):
        super().__init__(
            combat_pkg=combat_pkg,
            conserve_potions=conserve_potions,
            seed_offset=seed_offset,
        )
        self.encoder = SemanticThreeActMacroEncoder()


class VectorSemanticThreeActEnv:
    def __init__(self, *, combat_pkg: Path, num_envs: int = 8, seed: int = 0):
        self.num_envs = num_envs
        self.envs = [
            SemanticThreeActMacroEnv(combat_pkg=combat_pkg, conserve_potions=True, seed_offset=730 + seed * 37 + i)
            for i in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self) -> dict[str, np.ndarray]:
        res = list(self.pool.map(lambda e: e.reset()[0], self.envs))
        return {k: np.stack([r[k] for r in res], axis=0) for k in MACRO_OBS_KEYS}

    def step(self, actions: np.ndarray):
        def _one(pair):
            env, a = pair
            obs, rew, term, trunc, info = env.step(int(a))
            if term or trunc:
                obs, _ = env.reset()
            return obs, rew, term, trunc, info

        out = list(self.pool.map(_one, zip(self.envs, actions)))
        obs_b = {k: np.stack([o[0][k] for o in out], axis=0) for k in MACRO_OBS_KEYS}
        rews = np.array([o[1] for o in out], dtype=np.float32)
        terms = np.array([o[2] for o in out], dtype=bool)
        truncs = np.array([o[3] for o in out], dtype=bool)
        infos = [o[4] for o in out]
        return obs_b, rews, terms, truncs, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.pool.shutdown(wait=True)


def eval_7c_macro_split(
    model: MacroCandidateActorCritic,
    seeds: list[str],
    combat_pkg: Path,
    num_workers: int = 6,
) -> dict[str, Any]:
    model.eval()
    rep = evaluate_run_policy(
        seeds,
        lambda: Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True),
        lambda: SemanticThreeActRLMacroPolicy(model, greedy=True),
        name="7c_macro_dev",
        target_acts=3,
        num_workers=num_workers,
    )
    eps = rep["episodes"]
    n = max(1, len(eps))
    rep["act1_clear_rate"] = sum(1 for e in eps if e["act_index"] >= 1 or e["cleared"]) / n
    rep["act2_clear_rate"] = sum(1 for e in eps if e["act_index"] >= 2 or e["cleared"]) / n
    rep["victory_rate"] = rep["clear_rate"]
    return rep


def train_7c_macro(
    *,
    seed: int = 0,
    mode: str = "warmstart",
    init_ckpt: Path = ROOT / "experiments" / "stage6_3act_ppo" / "seed_1" / "best.pt",
    combat_pkg: Path = ROOT / "experiments" / "stage7c_combat_package",
    total_timesteps: int = 240000,
    num_envs: int = 8,
    num_steps: int = 128,
    lr: float = 2.0e-4,
    ent_start: float = 0.030,
    ent_end: float = 0.005,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    target_kl: float = 0.025,
    eval_every: int = 15,
) -> dict[str, Any]:
    seeds_doc = load_stage6_seeds()
    dev_seeds = seeds_doc["dev"]

    out_dir = ROOT / "experiments" / "stage7c_macro" / f"{mode}_seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = SemanticThreeActMacroEncoder()
    spec = enc.tensor_spec()

    if mode == "warmstart" and init_ckpt.exists():
        model, spec, _ = expand_macro_model_weights(init_ckpt, enc)
        print(f"[7C-Macro {mode} s={seed}] Net2Wider warm-started from {init_ckpt.relative_to(ROOT)}")
    else:
        model = MacroCandidateActorCritic(spec, state_hidden=224, cand_hidden=96)
        lr = max(lr, 3.0e-4)
        ent_start = max(ent_start, 0.040)
        print(f"[7C-Macro {mode} s={seed}] Scratch init (state_dim={spec['state_dim']}, act_dim={spec['action_feat_dim']})")

    init_dev = eval_7c_macro_split(model, dev_seeds, combat_pkg)
    best_score = (init_dev["victory_rate"], init_dev["act2_clear_rate"], init_dev["avg_total_floor"])
    print(
        f"[7C-Macro {mode} s={seed}] init dev: A1={init_dev['act1_clear_rate']*100:4.1f}% "
        f"A2={init_dev['act2_clear_rate']*100:4.1f}% V={init_dev['victory_rate']*100:4.1f}% "
        f"flr={init_dev['avg_total_floor']:.2f}"
    )

    config = {
        "stage": "stage7c-semantic-3act-macro",
        "mode": mode,
        "seed": seed,
        "combat_pkg": str(combat_pkg.relative_to(ROOT)),
        "init_ckpt": str(init_ckpt.relative_to(ROOT)) if mode == "warmstart" else None,
        "total_timesteps": total_timesteps,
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
        "state_hidden": 224,
        "cand_hidden": 96,
    }

    def save_ckpt(path: Path, rep: dict[str, Any], step: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "spec": spec,
                "config": config,
                "dev_metrics": {k: v for k, v in rep.items() if k != "episodes"},
                "step": step,
            },
            path,
        )

    save_ckpt(out_dir / "best.pt", init_dev, 0)

    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 4

    vec = VectorSemanticThreeActEnv(combat_pkg=combat_pkg, num_envs=num_envs, seed=seed)
    obs = vec.reset()
    history: list[dict[str, Any]] = [
        {
            "update": 0,
            "step": 0,
            "dev_act1": init_dev["act1_clear_rate"],
            "dev_act2": init_dev["act2_clear_rate"],
            "dev_victory": init_dev["victory_rate"],
            "dev_floor": init_dev["avg_total_floor"],
        }
    ]

    t0 = time.perf_counter()
    global_step = 0
    recent_v: list[float] = []
    recent_a2: list[float] = []

    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(1, num_updates)
            cur_lr = max(1.5e-5, lr * frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            cur_ent = ent_end + (ent_start - ent_end) * frac

            buf_obs = {
                k: np.zeros((num_steps, num_envs) + obs[k].shape[1:], dtype=obs[k].dtype)
                for k in MACRO_OBS_KEYS
            }
            buf_acts = np.zeros((num_steps, num_envs), dtype=np.int64)
            buf_logps = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_rews = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_dones = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_vals = np.zeros((num_steps, num_envs), dtype=np.float32)

            model.eval()
            for t in range(num_steps):
                for k in MACRO_OBS_KEYS:
                    buf_obs[k][t] = obs[k]
                with torch.no_grad():
                    t_obs = {k: torch.from_numpy(obs[k]) for k in MACRO_OBS_KEYS}
                    logits, vals = model.forward_dict(t_obs)
                    dist = torch.distributions.Categorical(logits=logits)
                    acts = dist.sample()
                    logps = dist.log_prob(acts)
                act_np = acts.numpy()
                buf_acts[t] = act_np
                buf_logps[t] = logps.numpy()
                buf_vals[t] = vals.numpy()

                next_obs, rews, terms, truncs, infos = vec.step(act_np)
                dones = np.logical_or(terms, truncs)
                buf_rews[t] = rews
                buf_dones[t] = dones.astype(np.float32)
                for inf in infos:
                    if "victory" in inf:
                        recent_v.append(1.0 if inf["victory"] else 0.0)
                        recent_a2.append(1.0 if inf["act2_cleared"] else 0.0)
                        if len(recent_v) > 200:
                            recent_v.pop(0)
                            recent_a2.pop(0)
                obs = next_obs
                global_step += num_envs

            with torch.no_grad():
                t_last = {k: torch.from_numpy(obs[k]) for k in MACRO_OBS_KEYS}
                _, next_val = model.forward_dict(t_last)
                next_val_np = next_val.numpy()

            adv = np.zeros_like(buf_rews)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(num_steps)):
                non_term = 1.0 - buf_dones[t]
                nv = next_val_np if t == num_steps - 1 else buf_vals[t + 1]
                delta = buf_rews[t] + gamma * nv * non_term - buf_vals[t]
                last_gae = delta + gamma * gae_lambda * non_term * last_gae
                adv[t] = last_gae
            returns = adv + buf_vals

            b_obs = {k: torch.from_numpy(buf_obs[k].reshape((batch_size,) + buf_obs[k].shape[2:])) for k in MACRO_OBS_KEYS}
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
                    mb_obs = {k: b_obs[k][mb] for k in MACRO_OBS_KEYS}
                    new_logits, new_val = model.forward_dict(mb_obs)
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
                if approx_kl > 1.5 * target_kl:
                    break

            y_var = float(np.var(returns))
            ev = 1.0 - float(np.var(returns - buf_vals)) / (y_var + 1e-8) if y_var > 1e-8 else 0.0

            if upd % eval_every == 0 or upd == num_updates:
                dev_rep = eval_7c_macro_split(model, dev_seeds, combat_pkg)
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = (dev_rep["victory_rate"], dev_rep["act2_clear_rate"], dev_rep["avg_total_floor"])
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                tr_v = float(np.mean(recent_v)) if recent_v else 0.0
                tr_a2 = float(np.mean(recent_a2)) if recent_a2 else 0.0
                print(
                    f"[7C-Macro {mode} s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| tr(A2={tr_a2*100:4.1f}% V={tr_v*100:4.1f}%) "
                    f"| dev(A1={dev_rep['act1_clear_rate']*100:4.1f}% A2={dev_rep['act2_clear_rate']*100:4.1f}% "
                    f"V={dev_rep['victory_rate']*100:4.1f}% flr={dev_rep['avg_total_floor']:5.2f}) "
                    f"| kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}"
                )
                history.append(
                    {
                        "update": upd,
                        "step": global_step,
                        "sps": sps,
                        "tr_act2": tr_a2,
                        "tr_victory": tr_v,
                        "dev_act1": dev_rep["act1_clear_rate"],
                        "dev_act2": dev_rep["act2_clear_rate"],
                        "dev_victory": dev_rep["victory_rate"],
                        "dev_floor": dev_rep["avg_total_floor"],
                        "approx_kl": approx_kl,
                        "entropy": ent_val,
                        "explained_var": ev,
                    }
                )
    finally:
        vec.close()

    final_dev = eval_7c_macro_split(model, dev_seeds, combat_pkg)
    save_ckpt(out_dir / "last.pt", final_dev, global_step)
    summary = {
        "config": config,
        "best_dev_victory": best_score[0],
        "best_dev_act2": best_score[1],
        "best_dev_floor": best_score[2],
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }
    save_json(summary, out_dir / "summary.json")
    print(
        f"[7C-Macro {mode} s={seed}] DONE best dev: V={best_score[0]*100:.1f}% "
        f"A2={best_score[1]*100:.1f}% flr={best_score[2]:.2f} ({summary['elapsed_s']:.0f}s)"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("warmstart", "scratch"), default="warmstart")
    ap.add_argument("--timesteps", type=int, default=240000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    args = ap.parse_args()
    train_7c_macro(
        seed=args.seed,
        mode=args.mode,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
