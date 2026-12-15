"""Stage 5 Macro RL Trainer: Behavioral Cloning warm-start + Masked PPO + GAE on Act 1 runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import MACRO_OBS_KEYS, MAX_MACRO_ACTIONS, MacroEncoder, load_stage4_seeds
from .model import MacroCandidateActorCritic
from .run_env import MACRO_TIERS, VectorMacroEnv


class RLMacroPolicy:
    """Evaluates a trained MacroCandidateActorCritic on `rl_phases`, Heuristic on locked phases."""

    def __init__(
        self,
        model: MacroCandidateActorCritic,
        rl_phases: frozenset[str],
        *,
        greedy: bool = True,
    ):
        self.model = model
        self.rl_phases = rl_phases
        self.greedy = greedy
        self.encoder = MacroEncoder()
        self.heuristic = HeuristicMacroPolicy()

    def reset_episode(self) -> None:
        self.heuristic.reset_episode()

    def _use_rl(self, run_state: dict[str, Any]) -> bool:
        ph = run_state["phase"]
        if ph not in self.rl_phases:
            return False
        acts = run_state.get("actions", [])
        if len(acts) <= 1 or len(acts) > MAX_MACRO_ACTIONS:
            return False
        if ph == "rewards" and not any(a.get("type") == "pick_card" for a in acts):
            return False
        return True

    def act(self, run_state: dict[str, Any]) -> int:
        if not self._use_rl(run_state):
            return self.heuristic.act(run_state)
        obs = self.encoder.encode(run_state)
        with torch.no_grad():
            batch = {k: torch.from_numpy(obs[k]).unsqueeze(0) for k in MACRO_OBS_KEYS}
            logits, _ = self.model.forward_dict(batch)
            if self.greedy:
                return int(torch.argmax(logits[0]).item())
            probs = torch.softmax(logits[0], dim=-1)
            return int(torch.multinomial(probs, 1).item())


def collect_bc_dataset(
    rl_phases: frozenset[str],
    n_runs: int = 800,
    num_workers: int = 8,
    combat_pkg: Path = ROOT / "experiments" / "stage4_combat_package",
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Collect expert HeuristicMacroPolicy trajectories on disjoint BC seeds (S4BC*)."""
    seeds = [f"S4BC{i}" for i in range(n_runs)]
    buckets: list[list[str]] = [[] for _ in range(num_workers)]
    for i, s in enumerate(seeds):
        buckets[i % num_workers].append(s)

    def worker(chunk: list[str]):
        enc = MacroEncoder()
        cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
        mp = HeuristicMacroPolicy()
        obs_rows: list[dict[str, np.ndarray]] = []
        act_rows: list[int] = []
        ret_rows: list[float] = []
        with Combat() as eng:
            for sd in chunk:
                mp.reset_episode()
                st = eng.run_reset(sd, character="Ironclad", ascension=0, act1="Overgrowth")
                ep_obs: list[dict[str, np.ndarray]] = []
                ep_acts: list[int] = []
                ep_floors: list[int] = []
                for _ in range(2200):
                    ph = st["phase"]
                    if int(st["act_index"]) >= 1 or ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        cs = st["combat"]
                        if not cs.get("actions"):
                            break
                        st = eng.run_step(cp.act(cs))
                    else:
                        acts = st.get("actions", [])
                        if not acts:
                            break
                        a_i = mp.act(st)
                        is_target = (
                            ph in rl_phases
                            and 1 < len(acts) <= MAX_MACRO_ACTIONS
                            and (ph != "rewards" or any(a.get("type") == "pick_card" for a in acts))
                        )
                        if is_target:
                            ep_obs.append(enc.encode(st))
                            ep_acts.append(a_i)
                            ep_floors.append(int(st["total_floor"]))
                        st = eng.run_step(a_i)
                cleared = int(st["act_index"]) >= 1 or st["phase"] == "victory"
                hp_r = float(st["hp"]) / max(1.0, float(st["max_hp"]))
                final_fl = int(st["total_floor"])
                term_r = (1.50 + 0.25 * hp_r) if cleared else -1.00
                for fl in ep_floors:
                    # Approximate undiscounted return-to-go for critic warm-start
                    ret_rows.append(term_r + 0.03 * max(0, final_fl - fl))
                obs_rows.extend(ep_obs)
                act_rows.extend(ep_acts)
        return obs_rows, act_rows, ret_rows

    all_obs: list[dict[str, np.ndarray]] = []
    all_acts: list[int] = []
    all_rets: list[float] = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for o, a, r in ex.map(worker, buckets):
            all_obs.extend(o)
            all_acts.extend(a)
            all_rets.extend(r)

    obs_dict = {k: np.stack([row[k] for row in all_obs], axis=0) for k in MACRO_OBS_KEYS}
    return obs_dict, np.array(all_acts, dtype=np.int64), np.array(all_rets, dtype=np.float32)


def run_bc_warmstart(
    model: MacroCandidateActorCritic,
    rl_phases: frozenset[str],
    n_runs: int,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 1e-3,
    label_smoothing: float = 0.06,
    seed: int = 0,
) -> dict[str, float]:
    t0 = time.perf_counter()
    obs_np, acts_np, rets_np = collect_bc_dataset(rl_phases, n_runs=n_runs)
    n = len(acts_np)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    model.train()
    last_ce = 0.0
    last_acc = 0.0
    for _ in range(epochs):
        perm = rng.permutation(n)
        ce_sum = 0.0
        correct = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            mb_obs = {k: torch.from_numpy(obs_np[k][idx]) for k in MACRO_OBS_KEYS}
            mb_act = torch.from_numpy(acts_np[idx])
            mb_ret = torch.from_numpy(rets_np[idx])
            logits, val = model.forward_dict(mb_obs)
            # Masked label smoothing only over valid legal actions (never leaks onto masked slots)
            if label_smoothing > 0.0:
                mask = mb_obs["action_mask"].float()
                n_valid = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                smooth_target = mask * (label_smoothing / n_valid)
                smooth_target.scatter_add_(1, mb_act.unsqueeze(1), torch.full((len(idx), 1), 1.0 - label_smoothing))
                log_p = F.log_softmax(logits, dim=-1)
                ce = -(smooth_target * torch.where(mb_obs["action_mask"], log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()
            else:
                ce = F.cross_entropy(logits, mb_act)
            vf = 0.5 * F.mse_loss(val, mb_ret)
            loss = ce + 0.25 * vf
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ce_sum += float(ce.item()) * len(idx)
            correct += int((logits.argmax(dim=-1) == mb_act).sum().item())
        last_ce = ce_sum / max(1, n)
        last_acc = correct / max(1, n)

    dt = time.perf_counter() - t0
    print(f"[BC Warm-Start] n_samples={n} ({n_runs} runs, ep={epochs}, smooth={label_smoothing}) | ce={last_ce:.4f} acc={last_acc*100:.1f}% | {dt:.1f}s")
    return {"bc_samples": float(n), "bc_ce": last_ce, "bc_acc": last_acc, "bc_s": dt}


def eval_dev(
    model: MacroCandidateActorCritic,
    rl_phases: frozenset[str],
    dev_seeds: list[str],
    combat_pkg: Path,
    num_workers: int = 6,
) -> dict[str, Any]:
    model.eval()
    return evaluate_run_policy(
        dev_seeds,
        lambda: Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True),
        lambda: RLMacroPolicy(model, rl_phases, greedy=True),
        name="dev_eval",
        target_acts=1,
        num_workers=num_workers,
    )


def train_macro(
    tier: str,
    *,
    seed: int = 0,
    total_timesteps: int = 80000,
    num_envs: int = 8,
    num_steps: int = 128,
    bc_runs: int = 800,
    bc_epochs: int = 8,
    bc_smooth: float = 0.06,
    lr: float | None = None,
    ent_start: float | None = None,
    ent_end: float = 0.004,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    target_kl: float = 0.03,
    eval_every: int = 8,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    rl_phases = MACRO_TIERS[tier]
    combat_pkg = ROOT / "experiments" / "stage4_combat_package"
    seeds_doc = load_stage4_seeds()
    dev_seeds = seeds_doc["dev"]

    mode_tag = "bc_ppo" if bc_runs > 0 else "scratch_ppo"
    if out_dir is None:
        out_dir = ROOT / "experiments" / f"stage5_{tier}_{mode_tag}" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = MacroEncoder()
    spec = enc.tensor_spec()
    model = MacroCandidateActorCritic(spec)

    bc_stats: dict[str, float] = {}
    if bc_runs > 0:
        bc_stats = run_bc_warmstart(
            model, rl_phases, n_runs=bc_runs, epochs=bc_epochs, label_smoothing=bc_smooth, seed=seed
        )

    # Evaluate initial policy (post-BC or random) on dev
    init_dev = eval_dev(model, rl_phases, dev_seeds, combat_pkg)
    best_score = (init_dev["clear_rate"], init_dev["avg_total_floor"])
    print(
        f"[{tier}/{mode_tag} s={seed}] init dev: clear={init_dev['clear_rate']*100:5.1f}% "
        f"floor={init_dev['avg_total_floor']:.2f} boss_conv={init_dev['boss_conversion_rate']*100:5.1f}%"
    )

    config = {
        "tier": tier,
        "rl_phases": sorted(rl_phases),
        "mode": mode_tag,
        "seed": seed,
        "bc_runs": bc_runs,
        "total_timesteps": total_timesteps,
        "num_envs": num_envs,
        "num_steps": num_steps,
        "lr": lr if lr is not None else (1.5e-4 if bc_runs > 0 else 3e-4),
        "ent_start": ent_start if ent_start is not None else (0.020 if bc_runs > 0 else 0.040),
        "ent_end": ent_end,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_coef": clip_coef,
        "vf_coef": vf_coef,
        "target_kl": target_kl,
    }

    def save_ckpt(path: Path, dev_rep: dict[str, Any], step: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "spec": spec,
                "config": config,
                "dev_metrics": {k: v for k, v in dev_rep.items() if k != "episodes"},
                "step": step,
            },
            path,
        )

    save_ckpt(out_dir / "best.pt", init_dev, 0)

    opt = torch.optim.Adam(model.parameters(), lr=config["lr"], eps=1e-5)
    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 4

    vec = VectorMacroEnv(num_envs=num_envs, rl_phases=rl_phases, seed=seed)
    obs = vec.reset()

    history: list[dict[str, Any]] = [
        {
            "update": 0,
            "step": 0,
            "dev_clear_rate": init_dev["clear_rate"],
            "dev_avg_floor": init_dev["avg_total_floor"],
            "dev_boss_conv": init_dev["boss_conversion_rate"],
            "dev_deck_size": init_dev["avg_deck_size"],
        }
    ]

    t_start = time.perf_counter()
    global_step = 0
    recent_clears: list[float] = []

    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(1, num_updates)
            cur_lr = max(1e-5, config["lr"] * frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            cur_ent = config["ent_end"] + (config["ent_start"] - config["ent_end"]) * frac

            # Rollout buffers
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
                    if "cleared" in inf:
                        recent_clears.append(1.0 if inf["cleared"] else 0.0)
                        if len(recent_clears) > 200:
                            recent_clears.pop(0)
                obs = next_obs
                global_step += num_envs

            # GAE advantage calculation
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

            # Flatten buffers
            b_obs = {k: torch.from_numpy(buf_obs[k].reshape((batch_size,) + buf_obs[k].shape[2:])) for k in MACRO_OBS_KEYS}
            b_acts = torch.from_numpy(buf_acts.reshape(-1))
            b_logps = torch.from_numpy(buf_logps.reshape(-1))
            b_adv = torch.from_numpy(adv.reshape(-1))
            b_rets = torch.from_numpy(returns.reshape(-1))
            b_vals = torch.from_numpy(buf_vals.reshape(-1))

            # PPO update epochs
            model.train()
            b_inds = np.arange(batch_size)
            approx_kl = 0.0
            ent_val = 0.0
            pg_val = 0.0
            vf_val = 0.0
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
                    pg_val = float(pg_loss.item())
                    vf_val = float(v_loss.item())
                if approx_kl > 1.5 * target_kl:
                    break

            y_var = float(np.var(returns))
            ev = 1.0 - float(np.var(returns - buf_vals)) / (y_var + 1e-8) if y_var > 1e-8 else 0.0

            if upd % eval_every == 0 or upd == num_updates:
                dev_rep = eval_dev(model, rl_phases, dev_seeds, combat_pkg)
                sps = global_step / max(1e-6, time.perf_counter() - t_start)
                tr_clr = float(np.mean(recent_clears)) if recent_clears else 0.0
                score = (dev_rep["clear_rate"], dev_rep["avg_total_floor"])
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                print(
                    f"[{tier}/{mode_tag} s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:5.0f} "
                    f"| tr_clr={tr_clr*100:4.1f}% dev_clr={dev_rep['clear_rate']*100:5.1f}% "
                    f"flr={dev_rep['avg_total_floor']:5.2f} deck={dev_rep['avg_deck_size']:4.1f} "
                    f"| kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}"
                )
                history.append(
                    {
                        "update": upd,
                        "step": global_step,
                        "sps": sps,
                        "train_clear_rate": tr_clr,
                        "dev_clear_rate": dev_rep["clear_rate"],
                        "dev_avg_floor": dev_rep["avg_total_floor"],
                        "dev_boss_conv": dev_rep["boss_conversion_rate"],
                        "dev_deck_size": dev_rep["avg_deck_size"],
                        "approx_kl": approx_kl,
                        "entropy": ent_val,
                        "explained_var": ev,
                        "pg_loss": pg_val,
                        "v_loss": vf_val,
                    }
                )
    finally:
        vec.close()

    final_dev = eval_dev(model, rl_phases, dev_seeds, combat_pkg)
    save_ckpt(out_dir / "last.pt", final_dev, global_step)
    summary = {
        "config": config,
        "bc_stats": bc_stats,
        "best_dev_clear_rate": best_score[0],
        "best_dev_avg_floor": best_score[1],
        "elapsed_s": time.perf_counter() - t_start,
        "history": history,
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=list(MACRO_TIERS.keys()))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=80000)
    ap.add_argument("--bc-runs", type=int, default=800)
    ap.add_argument("--bc-epochs", type=int, default=8)
    ap.add_argument("--bc-smooth", type=float, default=0.06)
    ap.add_argument("--eval-every", type=int, default=8)
    args = ap.parse_args()
    train_macro(
        tier=args.tier,
        seed=args.seed,
        total_timesteps=args.timesteps,
        bc_runs=args.bc_runs,
        bc_epochs=args.bc_epochs,
        bc_smooth=args.bc_smooth,
        eval_every=args.eval_every,
    )


if __name__ == "__main__":
    main()
