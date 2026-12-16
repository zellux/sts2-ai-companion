"""Optimization 7D Part 1: Act 2/3 Boss & Real-Run Specialized Combat RL (Combat v3).

Maintains strict Combat vs Macro separation (exact same `stage7c_combat_protocol.json`,
103 powers / 137 cards — zero macro map features leaked into Combat!).
Directly attacks the two combat walls exposed by the 7C X-ray:
  - 51% of Act 2 deaths happen at Act 2 Bosses (Insatiable, Kaiser Crab, Knowledge Demon)
  - 53% of Act 3 deaths happen at Act 3 Bosses (Aeonglass, Test Subject, Queen)
Changes vs 7C Combat v2:
  1. Harvests real Act 2/3 combat starts (especially Bosses & Elites) using our NEW
     `7C Combat + 7C Semantic Macro` across 160 disjoint training seeds (`S7DHARV_*`).
  2. Trains on 40% real harvested Act 2/3 states (2x Boss/Elite weight) + 60% Boss-heavy
     multi-act curriculum (20% A1 anchor, 40% A2, 40% A3; 50% Boss / 25% Elite / 25% Monster).
  3. Warm-starts from `experiments/stage7c_combat/seed_0/best.pt` with gentle LR & tight KL.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage2.protocol import Stage2Protocol
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from .export_7c import load_7c_combat_checkpoint
from .protocol_7c import load_or_build_7c_combat_protocol
from .train_7a_combat import (
    eval_multiact_cases,
    load_or_build_7a_seeds,
    sample_multiact_loadout,
)
from .train_7c_macro import Semantic7COnnxMacroPolicy


def harvest_7c_real_multiact_combats(
    protocol: Stage2Protocol,
    valid_encounters: set[str],
    n_runs: int = 160,
    num_workers: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest real Act 2 / Act 3 combat starts from disjoint seeds using 7C Combat + 7C Macro."""
    valid_cards = set(protocol.card_to_idx.keys())
    valid_relics = set(protocol.relic_to_idx.keys())
    valid_potions = set(protocol.potion_to_idx.keys())
    seeds = [f"S7DHARV{i}" for i in range(n_runs)]
    buckets = [seeds[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        cp = Stage2OnnxCombatPolicy(
            package_dir=ROOT / "experiments" / "stage7c_combat_package",
            conserve_potions=True,
        )
        mp = Semantic7COnnxMacroPolicy(package_dir=ROOT / "experiments" / "stage7c_macro_package")
        normal_found: list[dict[str, Any]] = []
        hard_found: list[dict[str, Any]] = []
        with Combat() as eng:
            for s in chunk:
                st = eng.run_reset(s)
                mp.reset_episode()
                seen_combat = None
                for _ in range(2500):
                    ph = st["phase"]
                    if int(st["act_index"]) >= 3 or ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        c = st["combat"]
                        fkey = (int(st["act_index"]), int(st["total_floor"]), c.get("encounter"))
                        if int(st["act_index"]) >= 1 and fkey != seen_combat:
                            seen_combat = fkey
                            enc_id = c.get("encounter")
                            if enc_id in valid_encounters:
                                deck = [
                                    {"kind": ck["kind"], "upgraded": int(ck.get("upgraded", 0))}
                                    for ck in st.get("deck", [])
                                    if ck.get("kind") in valid_cards
                                ]
                                relics = [
                                    rk["kind"]
                                    for rk in st.get("relics", [])
                                    if rk.get("kind") in valid_relics
                                ]
                                potions = [
                                    pk["kind"]
                                    for pk in c.get("potions", [])
                                    if pk.get("kind") in valid_potions
                                ]
                                if 8 <= len(deck) <= 50:
                                    item = {
                                        "act": "HIVE" if int(st["act_index"]) == 1 else "GLORY",
                                        "room": c.get("room", "Monster"),
                                        "encounter": enc_id,
                                        "hp": max(15, int(c["player"]["hp"])),
                                        "max_hp": int(c["player"]["max_hp"]),
                                        "max_energy": int(c.get("max_energy", 3)),
                                        "deck": deck,
                                        "relics": relics or ["BurningBlood"],
                                        "potions": potions,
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

    all_normal: list[dict[str, Any]] = []
    all_hard: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for nf, hf in pool.map(worker, buckets):
            all_normal.extend(nf)
            all_hard.extend(hf)
    return all_normal, all_hard


class BossFocusedMultiActCombatEnv:
    """Single-worker combat env oversampling Act 2/3 Bosses & real harvested 7C Act 2/3 runs."""

    def __init__(
        self,
        protocol: Stage2Protocol,
        by_act: dict[str, dict[str, list[str]]],
        harvested_normal: list[dict[str, Any]],
        harvested_hard: list[dict[str, Any]],
        seed_offset: int = 0,
        hp_penalty_coef: float = 0.35,
    ):
        self.protocol = protocol
        self.encoder = Stage2Encoder(protocol)
        self.by_act = by_act
        self.harvested_normal = harvested_normal
        self.harvested_hard = harvested_hard
        self.hp_penalty_coef = hp_penalty_coef
        self.rng = random.Random(740019 + seed_offset * 7919)
        self.engine = Combat()
        self.start_hp = 80
        self.max_hp = 80
        self.steps = 0
        self.raw_state: dict[str, Any] = {}
        self.enemy_init_hp = 1.0

    def close(self) -> None:
        self.engine.__exit__(None, None, None)

    def _sample_case(self) -> dict[str, Any]:
        u = self.rng.random()
        # 30% Real harvested Boss/Elite/Act-3 starts from 7C runs
        if self.harvested_hard and u < 0.30:
            base = dict(self.rng.choice(self.harvested_hard))
            base["seed"] = self.rng.randint(100000, 99999999)
            return base
        # 12% Real harvested Act 2 normal starts from 7C runs
        if self.harvested_normal and u < 0.42:
            base = dict(self.rng.choice(self.harvested_normal))
            base["seed"] = self.rng.randint(100000, 99999999)
            return base

        # 58% Synthetic multi-act Boss-heavy matchups: 18% A1 anchor, 41% A2 Hive, 41% A3 Glory
        act = self.rng.choices(["OVERGROWTH", "HIVE", "GLORY"], weights=[0.18, 0.41, 0.41], k=1)[0]
        if act == "OVERGROWTH":
            room = self.rng.choices(["Monster", "Elite", "Boss"], weights=[0.40, 0.30, 0.30], k=1)[0]
        else:
            room = self.rng.choices(["Monster", "Elite", "Boss"], weights=[0.25, 0.25, 0.50], k=1)[0]
        enc = self.rng.choice(self.by_act[act][room])
        c = sample_multiact_loadout(self.protocol, act, room, enc, self.rng)
        c["encounter"] = enc
        c["seed"] = self.rng.randint(100000, 99999999)
        return c

    def reset(self) -> dict[str, np.ndarray]:
        for _ in range(16):
            c = self._sample_case()
            st = self.engine.reset(
                seed=c["seed"],
                encounter=c["encounter"],
                hp=c["hp"],
                max_hp=c["max_hp"],
                max_energy=c.get("max_energy", 3),
                deck=c["deck"],
                relics=c["relics"],
                potions=c["potions"],
            )
            if (
                st["status"] in ("play", "decision")
                and st.get("actions")
                and len(st["actions"]) <= self.protocol.max_actions
                and len(st.get("enemies", [])) <= self.protocol.max_enemies
            ):
                self.raw_state = st
                self.start_hp = int(st["player"]["hp"])
                self.max_hp = max(1, int(st["player"]["max_hp"]))
                self.enemy_init_hp = max(1.0, float(sum(max(0, int(e["hp"])) for e in st.get("enemies", []))))
                self.steps = 0
                return self.encoder.encode(st, validate=False)
        raise RuntimeError("Failed to reset valid BossFocusedMultiActCombatEnv state.")

    def step(self, action_idx: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        st = self.engine.step(int(action_idx))
        self.raw_state = st
        self.steps += 1
        status = st["status"]
        if status == "won":
            hp_loss = max(0, self.start_hp - int(st["player"]["hp"]))
            rew = max(0.20, 1.0 - self.hp_penalty_coef * (float(hp_loss) / float(self.max_hp)))
            return self.encoder.encode(st, validate=False), rew, True, False, {"won": True}
        if status == "lost":
            rem_hp = float(sum(max(0, int(e["hp"])) for e in st.get("enemies", [])))
            dmg_frac = max(0.0, min(1.0, 1.0 - rem_hp / self.enemy_init_hp))
            # Bounded loss shaping [-1.0, -0.70] gives clean gradient even on tough Act 3 Bosses
            rew = -1.0 + 0.30 * dmg_frac
            return self.encoder.encode(st, validate=False), rew, True, False, {"won": False}
        if (
            self.steps >= 220
            or not st.get("actions")
            or len(st["actions"]) > self.protocol.max_actions
            or len(st.get("enemies", [])) > self.protocol.max_enemies
        ):
            return self.encoder.encode(st, validate=False), 0.0, False, True, {"won": False}
        return self.encoder.encode(st, validate=False), 0.0, False, False, {}


class VectorBossFocusedCombatEnv:
    def __init__(
        self,
        num_envs: int,
        protocol: Stage2Protocol,
        by_act: dict[str, dict[str, list[str]]],
        harvested_normal: list[dict[str, Any]],
        harvested_hard: list[dict[str, Any]],
        seed: int = 0,
    ):
        self.envs = [
            BossFocusedMultiActCombatEnv(protocol, by_act, harvested_normal, harvested_hard, seed_offset=seed * 41 + i)
            for i in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self) -> dict[str, np.ndarray]:
        res = list(self.pool.map(lambda e: e.reset(), self.envs))
        return {k: np.stack([r[k] for r in res], axis=0) for k in OBS_KEYS}

    def step(self, actions: np.ndarray):
        def _one(pair):
            env, a = pair
            obs, rew, term, trunc, info = env.step(int(a))
            final_obs = obs if (term or trunc) else None
            if term or trunc:
                obs = env.reset()
            return obs, final_obs, rew, term, trunc, info

        out = list(self.pool.map(_one, zip(self.envs, actions)))
        obs_b = {k: np.stack([o[0][k] for o in out], axis=0) for k in OBS_KEYS}
        finals = [o[1] for o in out]
        rews = np.array([o[2] for o in out], dtype=np.float32)
        terms = np.array([o[3] for o in out], dtype=bool)
        truncs = np.array([o[4] for o in out], dtype=bool)
        infos = [o[5] for o in out]
        return obs_b, finals, rews, terms, truncs, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.pool.shutdown(wait=True)


def _boss_dev_score(dev_rep: dict[str, Any]) -> tuple[float, float, float]:
    rows = dev_rep.get("rows", [])
    a23_boss = [r for r in rows if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
    boss_wr = sum(1 for r in a23_boss if r["won"]) / max(1, len(a23_boss))
    # Composite score prioritizes both overall win rate and Act 2/3 Boss strength
    composite = 0.70 * dev_rep["win_rate"] + 0.30 * boss_wr
    return (composite, dev_rep["win_rate"], -dev_rep["avg_hp_loss_on_win"])


def train_7d_combat(
    *,
    seed: int = 0,
    total_timesteps: int = 360000,
    num_envs: int = 8,
    num_steps: int = 256,
    lr: float = 5.5e-5,
    ent_start: float = 0.005,
    ent_end: float = 0.0012,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.15,
    vf_coef: float = 0.5,
    target_kl: float = 0.012,
    eval_every: int = 20,
    init_ckpt: Path = ROOT / "experiments" / "stage7c_combat" / "seed_0" / "best.pt",
) -> dict[str, Any]:
    protocol = load_or_build_7c_combat_protocol()
    seeds_doc = load_or_build_7a_seeds()
    by_act = seeds_doc["by_act"]
    dev_cases = seeds_doc["dev"]

    valid_encounters = {
        enc_id for act_rooms in by_act.values() for pool in act_rooms.values() for enc_id in pool
    }
    harv_norm, harv_hard = harvest_7c_real_multiact_combats(protocol, valid_encounters, n_runs=160, num_workers=6)
    print(
        f"[7D-Combat s={seed}] harvested real 7C starts: normal={len(harv_norm)}, "
        f"hard(Boss/Elite/A3)={len(harv_hard)}"
    )

    out_dir = ROOT / "experiments" / "stage7d_combat" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, ckpt_in = load_7c_combat_checkpoint(init_ckpt)
    spec = ckpt_in["spec"]
    cfg_in = ckpt_in.get("config", {})

    init_dev = eval_multiact_cases(model, dev_cases, protocol)
    init_rows = init_dev.get("rows", [])
    init_b23 = [r for r in init_rows if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
    init_b23_wr = sum(1 for r in init_b23 if r["won"]) / max(1, len(init_b23))
    print(
        f"[7D-Combat s={seed}] init dev: ALL={init_dev['win_rate']*100:5.1f}% "
        f"(A1={init_dev['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
        f"A2={init_dev['by_act']['HIVE']['win_rate']*100:5.1f}% "
        f"A3={init_dev['by_act']['GLORY']['win_rate']*100:5.1f}% "
        f"B23={init_b23_wr*100:4.1f}%) hpL={init_dev['avg_hp_loss_on_win']:4.1f}"
    )

    config = {
        "stage": "stage7d-boss-specialized-combat-v3",
        "seed": seed,
        "init_ckpt": str(init_ckpt.relative_to(ROOT)),
        "harvested_normal": len(harv_norm),
        "harvested_hard": len(harv_hard),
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
        "state_hidden": int(cfg_in.get("state_hidden", 256)),
        "cand_hidden": int(cfg_in.get("cand_hidden", 96)),
    }

    def save_ckpt(path: Path, dev_rep: dict[str, Any], step: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "spec": spec,
                "model_arch": ckpt_in.get("model_arch") or {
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

    best_score = _boss_dev_score(init_dev)
    save_ckpt(out_dir / "best.pt", init_dev, 0)

    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 8

    vec = VectorBossFocusedCombatEnv(num_envs, protocol, by_act, harv_norm, harv_hard, seed=740 + seed)
    obs = vec.reset()
    history = [{"update": 0, "step": 0, "dev_win_rate": init_dev["win_rate"], "b23_wr": init_b23_wr}]

    t0 = time.perf_counter()
    global_step = 0
    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(1, num_updates)
            cur_lr = max(8.0e-6, lr * frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            cur_ent = ent_end + (ent_start - ent_end) * frac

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
                dev_rep = eval_multiact_cases(model, dev_cases, protocol)
                rows = dev_rep.get("rows", [])
                b23 = [r for r in rows if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
                b23_wr = sum(1 for r in b23 if r["won"]) / max(1, len(b23))
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = _boss_dev_score(dev_rep)
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                print(
                    f"[7D-Combat s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| dev ALL={dev_rep['win_rate']*100:5.1f}% "
                    f"(A1={dev_rep['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
                    f"A2={dev_rep['by_act']['HIVE']['win_rate']*100:5.1f}% "
                    f"A3={dev_rep['by_act']['GLORY']['win_rate']*100:5.1f}% "
                    f"B23={b23_wr*100:4.1f}%) hpL={dev_rep['avg_hp_loss_on_win']:4.1f} "
                    f"| kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}"
                )
                history.append(
                    {
                        "update": upd,
                        "step": global_step,
                        "dev_win_rate": dev_rep["win_rate"],
                        "b23_wr": b23_wr,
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
        "best_composite": best_score[0],
        "best_dev_win_rate": best_score[1],
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=360000)
    ap.add_argument("--eval-every", type=int, default=20)
    args = ap.parse_args()
    train_7d_combat(seed=args.seed, total_timesteps=args.timesteps, eval_every=args.eval_every)


if __name__ == "__main__":
    main()
