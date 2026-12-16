"""Stage 7G: Win-Only Boss Reward Combat v5 (same model size as 7E Combat v4).

Fixes observed in the 7F Act 2 Boss deep-dive (`diagnose_act2_boss.py`):
  1. Boss reward misalignment: the 7D/7E boss-focused env paid `1 - 0.35 * hp_loss` on every win,
     including Boss fights. At A0 the next act's Ancient heals all missing HP after the Act 1/2 Boss,
     and the run ends after the Act 3 Boss, so HP kept in a Boss fight is worth nothing. Boss wins now
     pay a flat `+1.0`; Monster/Elite fights keep the HP penalty (HP carries over between them).
  2. Training starts are harvested from real 7F runs (7E Combat v4 + 7F Macro) on the fixed bridge
     (hooked `s.max_energy()`), so 4/5-energy Act 2/3 Boss fights are in the data.
  3. Every dev evaluation is appended to `train_log.jsonl` so curves survive the terminal.

No vocabulary or architecture change: warm-starts directly from the 7E Combat v4 checkpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from combat import Combat
from ..protocol import ROOT
from ..stage2.env import OBS_KEYS
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from .export_7c import load_7c_combat_checkpoint
from .protocol_7e import load_or_build_7e_protocol
from .train_7a_combat import eval_multiact_cases, load_or_build_7a_seeds
from .train_7d_combat import BossFocusedMultiActCombatEnv, VectorBossFocusedCombatEnv, _boss_dev_score
from .train_7e_combat import export_7e_combat_onnx
from .train_7e_macro import Cycle5OnnxMacroPolicy

INIT_7E_CKPT = ROOT / "experiments" / "stage7e_combat" / "seed_1" / "last.pt"


def harvest_7f_real_combats(protocol, valid_encounters: set[str], n_runs: int = 240, num_workers: int = 8):
    """Act 2/3 combat starts from real 7E Combat v4 + 7F Macro runs (fixed max-energy bridge)."""
    valid_cards = set(protocol.card_to_idx.keys())
    valid_relics = set(protocol.relic_to_idx.keys())
    valid_potions = set(protocol.potion_to_idx.keys())
    seeds = [f"S7GHARV{i}" for i in range(n_runs)]
    buckets = [seeds[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[str]):
        cp = Stage2OnnxCombatPolicy(package_dir=ROOT / "experiments" / "stage7e_combat_package", conserve_potions=True)
        mp = Cycle5OnnxMacroPolicy(ROOT / "experiments" / "stage7f_macro_package")
        normal_found, hard_found = [], []
        with Combat() as eng:
            for s in chunk:
                st = eng.run_reset(s)
                mp.reset_episode()
                seen = None
                for _ in range(3000):
                    ph = st["phase"]
                    if int(st["act_index"]) >= 3 or ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        c = st["combat"]
                        fkey = (int(st["act_index"]), int(st["total_floor"]), c.get("encounter"))
                        if int(st["act_index"]) >= 1 and fkey != seen:
                            seen = fkey
                            enc_id = c.get("encounter")
                            deck = [
                                {"kind": ck["kind"], "upgraded": int(ck.get("upgraded", 0))}
                                for ck in st.get("deck", [])
                                if ck.get("kind") in valid_cards and ck.get("kind") != "MadScience"
                            ]
                            if enc_id in valid_encounters and 8 <= len(deck) <= 50:
                                item = {
                                    "act": "HIVE" if int(st["act_index"]) == 1 else "GLORY",
                                    "room": c.get("room", "Monster"),
                                    "encounter": enc_id,
                                    "hp": max(15, int(c["player"]["hp"])),
                                    "max_hp": int(c["player"]["max_hp"]),
                                    # Base energy: relic hooks (+1 Energy relics) are re-applied by the engine.
                                    "max_energy": 3,
                                    "obs_max_energy": int(c.get("max_energy", 3)),
                                    "deck": deck,
                                    "relics": [r["kind"] for r in st.get("relics", []) if r.get("kind") in valid_relics]
                                    or ["BurningBlood"],
                                    "potions": [p["kind"] for p in c.get("potions", []) if p.get("kind") in valid_potions],
                                }
                                if item["room"] in ("Boss", "Elite") or item["act"] == "GLORY":
                                    hard_found.append(item)
                                else:
                                    normal_found.append(item)
                        if not c.get("actions"):
                            break
                        st = eng.run_step(cp.act(c))
                    else:
                        if not st.get("actions"):
                            break
                        st = eng.run_step(mp.act(st))
        return normal_found, hard_found

    all_n, all_h = [], []
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for nf, hf in pool.map(worker, buckets):
            all_n.extend(nf)
            all_h.extend(hf)
    return all_n, all_h


class WinOnlyBossCombatEnv(BossFocusedMultiActCombatEnv):
    """Boss wins pay a flat +1.0 (HP after a Boss is worthless at A0); other rooms keep the HP penalty."""

    def reset(self) -> dict[str, np.ndarray]:
        obs = super().reset()
        self.room = self.raw_state.get("room", "Monster")
        return obs

    def step(self, action_idx: int):
        obs, rew, term, trunc, info = super().step(action_idx)
        if term and info.get("won") and self.room == "Boss":
            rew = 1.0
        return obs, rew, term, trunc, info


class VectorWinOnlyBossCombatEnv(VectorBossFocusedCombatEnv):
    def __init__(self, num_envs, protocol, by_act, harvested_normal, harvested_hard, seed: int = 0):
        self.envs = [
            WinOnlyBossCombatEnv(protocol, by_act, harvested_normal, harvested_hard, seed_offset=seed * 41 + i)
            for i in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)


def _summ(dev_rep: dict[str, Any]) -> dict[str, float]:
    rows = dev_rep.get("rows", [])
    b23 = [r for r in rows if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
    b2 = [r for r in rows if r["room"] == "Boss" and r["act"] == "HIVE"]
    return {
        "all": dev_rep["win_rate"],
        "a1": dev_rep["by_act"]["OVERGROWTH"]["win_rate"],
        "a2": dev_rep["by_act"]["HIVE"]["win_rate"],
        "a3": dev_rep["by_act"]["GLORY"]["win_rate"],
        "b23": sum(1 for r in b23 if r["won"]) / max(1, len(b23)),
        "b2": sum(1 for r in b2 if r["won"]) / max(1, len(b2)),
        "hp_loss_on_win": dev_rep["avg_hp_loss_on_win"],
    }


def train_7g_combat(
    *,
    seed: int = 0,
    total_timesteps: int = 280000,
    num_envs: int = 8,
    num_steps: int = 256,
    lr: float = 5.0e-5,
    ent_start: float = 0.005,
    ent_end: float = 0.0012,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.15,
    vf_coef: float = 0.5,
    target_kl: float = 0.012,
    eval_every: int = 20,
    harvest_runs: int = 240,
    init_ckpt: Path = INIT_7E_CKPT,
) -> dict[str, Any]:
    protocol = load_or_build_7e_protocol()
    seeds_doc = load_or_build_7a_seeds()
    by_act = seeds_doc["by_act"]
    dev_cases = seeds_doc["dev"]
    valid_encounters = {enc for rooms in by_act.values() for pool in rooms.values() for enc in pool}

    out_dir = ROOT / "experiments" / "stage7g_combat" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_path.write_text("")

    def log(rec: dict[str, Any]) -> None:
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    harv_norm, harv_hard = harvest_7f_real_combats(protocol, valid_encounters, n_runs=harvest_runs)
    n_boss = sum(1 for h in harv_hard if h["room"] == "Boss")
    n_e4 = sum(1 for h in harv_norm + harv_hard if h["obs_max_energy"] >= 4)
    print(
        f"[7G-Combat s={seed}] harvested 7F starts: norm={len(harv_norm)} hard={len(harv_hard)} "
        f"(boss={n_boss}, max_energy>=4: {n_e4})",
        flush=True,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, ckpt_in = load_7c_combat_checkpoint(init_ckpt)
    arch = ckpt_in.get("model_arch") or {}
    spec = ckpt_in["spec"]
    config = {
        "stage": "stage7g-win-only-boss-combat-v5",
        "seed": seed,
        "init_ckpt": str(init_ckpt.relative_to(ROOT)),
        "total_timesteps": total_timesteps,
        "lr": lr,
        "boss_win_reward": 1.0,
        "non_boss_hp_penalty_coef": 0.35,
        "harvest_runs": harvest_runs,
        "state_hidden": int(arch.get("state_hidden", 256)),
        "cand_hidden": int(arch.get("cand_hidden", 96)),
    }

    def save_ckpt(path: Path, dev_rep: dict[str, Any], step: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "spec": spec,
                "model_arch": arch,
                "config": config,
                "dev_metrics": {k: v for k, v in dev_rep.items() if k != "rows"},
                "step": step,
            },
            path,
        )

    init_dev = eval_multiact_cases(model, dev_cases, protocol)
    best_score = _boss_dev_score(init_dev)
    save_ckpt(out_dir / "best.pt", init_dev, 0)
    s0 = _summ(init_dev)
    log({"step": 0, "upd": 0, **s0, "best": True})
    print(f"[7G-Combat s={seed}] step-0 (7E v4) dev: {json.dumps({k: round(v, 3) for k, v in s0.items()})}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 8

    vec = VectorWinOnlyBossCombatEnv(num_envs, protocol, by_act, harv_norm, harv_hard, seed=770 + seed)
    obs = vec.reset()
    t0 = time.perf_counter()
    global_step = 0
    recent_rew: list[float] = []
    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(1, num_updates)
            for pg in opt.param_groups:
                pg["lr"] = max(8.0e-6, lr * frac)
            cur_ent = ent_end + (ent_start - ent_end) * frac

            buf_obs = {k: np.zeros((num_steps, num_envs) + obs[k].shape[1:], dtype=obs[k].dtype) for k in OBS_KEYS}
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
                    logits, vals = model(*[torch.from_numpy(obs[k]) for k in OBS_KEYS])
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
                recent_rew.extend(rews[terms].tolist())
                if truncs.any():
                    for ei in np.flatnonzero(truncs):
                        fo = final_obs[ei]
                        with torch.no_grad():
                            _, fv = model(*[torch.from_numpy(fo[k]).unsqueeze(0) for k in OBS_KEYS])
                            buf_trunc_vals[t, ei] = float(fv[0].item())
                obs = next_obs
                global_step += num_envs

            with torch.no_grad():
                _, next_val = model(*[torch.from_numpy(obs[k]) for k in OBS_KEYS])
                next_val_np = next_val.numpy()

            adv = np.zeros_like(buf_rews)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(num_steps)):
                term, trunc = buf_terms[t], buf_truncs[t]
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
            approx_kl, ent_val = 0.0, 0.0
            for _epoch in range(4):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = b_inds[start : start + minibatch_size]
                    new_logits, new_val = model(*[b_obs[k][mb] for k in OBS_KEYS])
                    dist = torch.distributions.Categorical(logits=new_logits)
                    new_lp = dist.log_prob(b_acts[mb])
                    entropy = dist.entropy().mean()
                    logratio = new_lp - b_logps[mb]
                    ratio = torch.exp(logratio)
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                    v_clip = b_vals[mb] + torch.clamp(new_val - b_vals[mb], -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_rets[mb]) ** 2, (v_clip - b_rets[mb]) ** 2).mean()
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
                dev_rep = eval_multiact_cases(model, dev_cases, protocol)
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = _boss_dev_score(dev_rep)
                is_best = score > best_score
                if is_best:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                save_ckpt(out_dir / f"step_{global_step}.pt", dev_rep, global_step)
                sm = _summ(dev_rep)
                tr = float(np.mean(recent_rew)) if recent_rew else 0.0
                recent_rew.clear()
                log({"step": global_step, "upd": upd, **sm, "train_terminal_rew": tr, "kl": approx_kl,
                     "ent": ent_val, "ev": ev, "sps": sps, "best": is_best})
                print(
                    f"[7G-Combat s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| tr_rew={tr:+.3f} | dev ALL={sm['all']*100:5.1f}% A1={sm['a1']*100:5.1f}% "
                    f"A2={sm['a2']*100:5.1f}% A3={sm['a3']*100:5.1f}% B23={sm['b23']*100:4.1f}% "
                    f"hpL={sm['hp_loss_on_win']:4.1f} | kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}"
                    f"{' *BEST*' if is_best else ''}",
                    flush=True,
                )
    finally:
        vec.close()

    final_dev = eval_multiact_cases(model, dev_cases, protocol)
    save_ckpt(out_dir / "last.pt", final_dev, global_step)
    return {"best_composite": best_score[0], "best_dev_win_rate": best_score[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=280000)
    ap.add_argument("--harvest-runs", type=int, default=240)
    ap.add_argument("--export-ckpt", type=Path, default=None)
    args = ap.parse_args()
    if args.export_ckpt is not None:
        out_dir = ROOT / "experiments" / "stage7g_combat_package"
        manifest = export_7e_combat_onnx(args.export_ckpt, out_dir=out_dir)
        manifest["protocol_version"] = "stage7e-combat-v4"  # unchanged vocabulary / tensor spec
        manifest["stage"] = "stage7g-win-only-boss-combat-v5"
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return
    train_7g_combat(seed=args.seed, total_timesteps=args.timesteps, harvest_runs=args.harvest_runs)


if __name__ == "__main__":
    main()
