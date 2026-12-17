"""Cycle 6 (Stage 7F): Loop-Proof Campfire & Energy-Aware Macro RL Trainer.

Fixes the exact two issues surfaced after Cycle 5 (Stage 7E):
  1. Campfire `SMITH -> cancel_select` reward-hacking loop (`19,225 / 19,509 = 98.5%` Smith,
     13/100 runs timing out in infinite menu loops, dragging Act 1 Clear from 85% -> 72%):
     - ZERO shaping for opening any cancellable submenu (`rest_option(SMITH)` = 0, `remove_card` = 0).
     - Stronger cancel/backtrack penalty (`cancel_select` / `deselect_card` = -0.08).
     - Shaping triggered STRICTLY by irreversible post-step state deltas
       (`upgraded_count` increase, `Strike`/`Curse` count decrease, `HEAL` consumption, +1 Energy relic pickup).
     - Gentle low-HP survival nudge (`+0.04` for `HEAL` when `hp_ratio < 0.45`, `-0.05` when `hp_ratio >= 0.85`).
  2. Uses the fixed Rust bridge (`s.max_energy()`) so Combat & Macro diagnostics see true 4+/5+ energy turns.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage5.export_macro_onnx import MacroOnnxWrapper
from ..stage5.model import MacroCandidateActorCritic
from ..stage6.protocol import load_stage6_seeds
from ..stage6.run_env import ThreeActMacroEnv
from .protocol_7e import (
    MAX_ENERGY_RELICS,
    Cycle5MacroEncoder,
    expand_7d_to_7e_macro_weights,
)
from .train_7e_macro import Cycle5OnnxMacroPolicy, Cycle5RLMacroPolicy


class Cycle6MacroEnv(ThreeActMacroEnv):
    """Loop-proof 3-Act Macro Env: shaping fires ONLY on irreversible state transitions."""

    def __init__(self, *, combat_pkg: Path, conserve_potions: bool = True, seed_offset: int = 0):
        super().__init__(
            combat_pkg=combat_pkg,
            conserve_potions=conserve_potions,
            seed_offset=seed_offset,
        )
        self.encoder = Cycle5MacroEncoder()

    def _advance(self) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs, rew, term, trunc, info = super()._advance()
        if term and info.get("victory"):
            rew += 2.00  # Strong 3-Act Victory signal (+4.50 total)
        return obs, rew, term, trunc, info

    def step(self, action_idx: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        st = self.raw_state
        acts = st.get("actions", [])
        chosen = acts[action_idx]
        atype = chosen.get("type", "")
        deck_before = st.get("deck", [])
        deck_len = len(deck_before)
        upg_before = sum(1 for c in deck_before if int(c.get("upgraded", 0)) > 0)
        strikes_before = sum(1 for c in deck_before if c.get("kind") == "StrikeIronclad")
        defends_before = sum(1 for c in deck_before if c.get("kind") == "DefendIronclad")
        curses_before = sum(1 for c in deck_before if c.get("card_type") == "Curse")
        non_starter_upg = any(
            c.get("upgradable") and c.get("kind") not in ("StrikeIronclad", "DefendIronclad")
            for c in deck_before
        )
        hp = float(st.get("hp", 80))
        max_hp = max(1.0, float(st.get("max_hp", 80)))
        hp_ratio = hp / max_hp
        act_before = int(st.get("act_index", 0))
        phase_before = st.get("phase", "")
        had_pick_card = phase_before == "rewards" and any(a.get("type") == "pick_card" for a in acts)

        # Execute engine step first so we can verify irreversible state deltas!
        self.raw_state = self.engine.run_step(int(action_idx))
        self._steps += 1

        deck_after = self.raw_state.get("deck", [])
        upg_after = sum(1 for c in deck_after if int(c.get("upgraded", 0)) > 0)
        strikes_after = sum(1 for c in deck_after if c.get("kind") == "StrikeIronclad")
        defends_after = sum(1 for c in deck_after if c.get("kind") == "DefendIronclad")
        curses_after = sum(1 for c in deck_after if c.get("card_type") == "Curse")

        shaping = 0.0
        # 1. Strict cancel/backtrack penalty -> any open->cancel cycle is strictly -0.08!
        if atype in ("deselect_card", "cancel_select"):
            shaping -= 0.08

        # 2. Irreversible Campfire HEAL balance (SMITH opening gets 0.0!)
        elif atype == "rest_option":
            kind = chosen.get("kind", "")
            if kind == "HEAL":
                if hp_ratio >= 0.85:
                    shaping -= 0.05
                elif hp_ratio < 0.45:
                    shaping += 0.04

        # 3. Irreversible +1 Max Energy relic pickup
        elif atype in ("ancient_option", "take_relic", "buy_relic"):
            rk = str(chosen.get("relic_kind") or chosen.get("kind") or "")
            if rk in MAX_ENERGY_RELICS:
                shaping += 0.14

        # 4. Irreversible confirmed card selection (verified by actual deck delta!)
        elif atype == "select_card":
            purpose = str(chosen.get("purpose", "")).lower()
            card = chosen.get("card") or {}
            ck = card.get("kind", "")
            ctype = card.get("card_type", "")
            if ("upgrade" in purpose or "smith" in purpose) and upg_after > upg_before:
                if ck not in ("StrikeIronclad", "DefendIronclad"):
                    shaping += 0.08 if hp_ratio >= 0.50 else 0.02
                elif non_starter_upg:
                    shaping -= 0.03
            elif ("remove" in purpose or "transform" in purpose) and (
                strikes_after < strikes_before
                or curses_after < curses_before
                or defends_after < defends_before
            ):
                if ck == "StrikeIronclad" or ctype == "Curse":
                    shaping += 0.14
                elif ck == "DefendIronclad" and strikes_before > 0:
                    shaping -= 0.06

        # 5. Deck bloat discipline (irreversible card pick/skip)
        elif atype in ("pick_card", "buy_card"):
            card = chosen.get("card") or {}
            is_pwr = card.get("card_type") == "Power"
            if deck_len >= 20 and not is_pwr:
                shaping -= min(0.05, 0.015 + 0.004 * (deck_len - 20))
        elif had_pick_card and atype in ("skip_reward", "proceed"):
            if deck_len >= 20:
                shaping += 0.02

        obs, rew, term, trunc, info = self._advance()
        if int(self.raw_state.get("act_index", 0)) >= 2 and act_before < 2:
            shaping += 0.50
        return obs, rew + shaping, term, trunc, info


class VectorCycle6MacroEnv:
    def __init__(self, *, combat_pkg: Path, num_envs: int = 8, seed: int = 0, env_cls: type | None = None):
        env_cls = env_cls or Cycle6MacroEnv
        self.envs = [
            env_cls(combat_pkg=combat_pkg, conserve_potions=True, seed_offset=866 + seed * 41 + i)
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


def eval_7f_macro_split(
    model: MacroCandidateActorCritic,
    seeds: list[str],
    combat_pkg: Path,
    num_workers: int = 8,
) -> dict[str, Any]:
    model.eval()
    rep = evaluate_run_policy(
        seeds,
        lambda: Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True),
        lambda: Cycle5RLMacroPolicy(model, greedy=True),
        name="7f_macro_dev",
        target_acts=3,
        num_workers=num_workers,
    )
    eps = rep["episodes"]
    n = max(1, len(eps))
    rep["act1_clear_rate"] = sum(1 for e in eps if e["act_index"] >= 1 or e["cleared"]) / n
    rep["act2_clear_rate"] = sum(1 for e in eps if e["act_index"] >= 2 or e["cleared"]) / n
    rep["victory_rate"] = rep["clear_rate"]
    rep["timeouts"] = sum(1 for e in eps if e.get("phase") not in ("victory", "game_over"))
    return rep


def export_7f_macro_onnx(
    checkpoint_path: Path,
    out_dir: Path = ROOT / "experiments" / "stage7f_macro_package",
    n_snapshots: int = 80,
    *, snapshots=None, stage="stage7f-cycle6-macro", protocol="run-v4-zero-blindspot-cycle6",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    spec = ckpt["spec"]
    core = MacroCandidateActorCritic(
        spec,
        state_hidden=int(cfg.get("state_hidden", 224)),
        cand_hidden=int(cfg.get("cand_hidden", 96)),
    )
    core.load_state_dict(ckpt["model_state_dict"])
    core.eval()
    wrapper = MacroOnnxWrapper(core).eval()
    enc = Cycle5MacroEncoder()

    dummy = (
        torch.zeros(1, spec["state_dim"], dtype=torch.float32),
        torch.zeros(1, spec["max_relics"], dtype=torch.long),
        torch.zeros(1, spec["max_potions"], dtype=torch.long),
        torch.zeros(1, spec["max_actions"], dtype=torch.long),
        torch.zeros(1, spec["max_actions"], dtype=torch.long),
        torch.zeros(1, spec["max_actions"], dtype=torch.long),
        torch.zeros(1, spec["max_actions"], spec["action_feat_dim"], dtype=torch.float32),
        torch.ones(1, spec["max_actions"], dtype=torch.bool),
    )
    onnx_path = out_dir / "model.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=list(MACRO_OBS_KEYS),
        output_names=["logits", "probs", "value"],
        dynamic_axes={k: {0: "batch"} for k in list(MACRO_OBS_KEYS) + ["logits", "probs", "value"]},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    if snapshots is not None:
        snaps = snapshots
    else:
        seeds_doc = load_stage6_seeds()
        snaps: list[dict[str, np.ndarray]] = []
        with Combat() as eng:
            for sd in seeds_doc["dev"][:15]:
                if len(snaps) >= n_snapshots:
                    break
                st = eng.run_reset(sd)
                for _ in range(400):
                    if len(snaps) >= n_snapshots:
                        break
                    ph = st["phase"]
                    if ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        if not st["combat"].get("actions"):
                            break
                        st = eng.run_step(0)
                        continue
                    acts = st.get("actions", [])
                    if not acts:
                        break
                    if 1 < len(acts) <= spec["max_actions"]:
                        snaps.append(enc.encode(st))
                    st = eng.run_step(0)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(10):
        session.run(None, {k: snaps[0][k][None, :] for k in MACRO_OBS_KEYS})

    max_prob_diff, max_val_diff, top1_ok = 0.0, 0.0, 0
    lat_ms: list[float] = []
    for obs in snaps:
        with torch.no_grad():
            _, pt_p, pt_v = wrapper(*[torch.from_numpy(obs[k]).unsqueeze(0) for k in MACRO_OBS_KEYS])
            pt_p_np, pt_v_f = pt_p.numpy()[0], float(pt_v.numpy()[0])
        t0 = time.perf_counter()
        _, ort_p, ort_v = session.run(None, {k: obs[k][None, :] for k in MACRO_OBS_KEYS})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_p_np - ort_p[0]))))
        max_val_diff = max(max_val_diff, abs(pt_v_f - float(ort_v[0])))
        if int(np.argmax(pt_p_np)) == int(np.argmax(ort_p[0])):
            top1_ok += 1

    assert max_prob_diff < 1e-4 and max_val_diff < 1e-4
    parity = {
        "n_snapshots": len(snaps),
        "max_prob_abs_diff": max_prob_diff,
        "max_value_abs_diff": max_val_diff,
        "top1_match_rate": top1_ok / max(1, len(snaps)),
        "ort_cpu_latency_ms_p50": float(np.percentile(lat_ms, 50)),
        "ort_cpu_latency_ms_p95": float(np.percentile(lat_ms, 95)),
    }
    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    manifest = {
        "protocol_version": protocol,
        "stage": stage,
        "game_version": "sts2-0.111.0",
        "character": "Ironclad",
        "ascension": 0,
        "acts": ["OVERGROWTH", "HIVE", "GLORY"],
        "onnx_file": "model.onnx",
        "onnx_sha256": sha256,
        "tensor_spec": spec,
        "input_names": list(MACRO_OBS_KEYS),
        "source_checkpoint": str(checkpoint_path.resolve().relative_to(ROOT)),
        "training_config": cfg,
        "dev_metrics": ckpt.get("dev_metrics", {}),
        "onnx_parity": parity,
    }
    save_json(manifest, out_dir / "manifest.json")
    print(
        f"Exported {stage} Macro ONNX to {out_dir} ({onnx_path.stat().st_size / 1024:.0f} KB, "
        f"top1={top1_ok}/{len(snaps)}, p95={parity['ort_cpu_latency_ms_p95']:.3f} ms)"
    )
    return manifest


def train_7f_macro(
    *,
    seed: int = 0,
    init_mode: str = "from_7e",
    resume_ckpt: Path | None = None,
    combat_pkg: Path = ROOT / "experiments" / "stage7e_combat_package",
    total_timesteps: int = 320000,
    num_envs: int = 10,
    num_steps: int = 128,
    eval_workers: int = 8,
    lr: float = 1.6e-4,
    ent_start: float = 0.040,
    ent_end: float = 0.005,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    target_kl: float = 0.025,
    eval_every: int = 15,
    env_cls: type | None = None,
    out_root: Path = ROOT / "experiments" / "stage7f_macro",
    init_ckpt_override: Path | None = None,
    dev_seeds: list[str] | None = None,
    log_name: str = "7F-Macro",
) -> dict[str, Any]:
    import json as _json

    if dev_seeds is None:
        dev_seeds = load_stage6_seeds()["dev"]

    tag_name = f"{init_mode}_seed_{seed}"
    out_dir = out_root / tag_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_path.write_text("")

    def _log(rec: dict[str, Any]) -> None:
        with log_path.open("a") as f:
            f.write(_json.dumps(rec) + "\n")

    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = Cycle5MacroEncoder()
    if init_ckpt_override is not None:
        resume_ckpt = init_ckpt_override
    if resume_ckpt is not None and resume_ckpt.exists():
        init_ckpt = resume_ckpt
        rck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        spec = rck["spec"]
        model = MacroCandidateActorCritic(spec, state_hidden=224, cand_hidden=96)
        model.load_state_dict(rck["model_state_dict"])
        print(f"[{log_name} {tag_name}] Resumed from {init_ckpt.resolve().relative_to(ROOT)} (step={rck.get('step', 0)})")
    elif init_mode == "from_7e":
        init_ckpt = ROOT / "experiments" / "stage7e_macro" / "seed_0" / "best.pt"
        rck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        spec = rck["spec"]
        model = MacroCandidateActorCritic(spec, state_hidden=224, cand_hidden=96)
        model.load_state_dict(rck["model_state_dict"])
        print(f"[{log_name} {tag_name}] Warm-start from 7E {init_ckpt.relative_to(ROOT)}")
    else:
        init_ckpt = ROOT / "experiments" / "stage7d_macro" / "warmstart_seed_0" / "best.pt"
        model, spec, _ = expand_7d_to_7e_macro_weights(init_ckpt, enc)
        print(f"[{log_name} {tag_name}] Clean Net2Wider from 7D {init_ckpt.relative_to(ROOT)}")

    init_dev = eval_7f_macro_split(model, dev_seeds, combat_pkg, num_workers=eval_workers)

    def _dev_score(rep: dict[str, Any]) -> tuple[float, float, float]:
        # Penalize any timeout/looping checkpoint heavily so a looping model can never win BEST!
        timeout_pen = 0.25 * rep.get("timeouts", 0)
        comp = (
            3.5 * rep["victory_rate"]
            + 1.2 * rep["act2_clear_rate"]
            + 0.4 * rep["act1_clear_rate"]
            + 0.015 * rep["avg_total_floor"]
            - timeout_pen
        )
        return (comp, rep["victory_rate"], rep["act2_clear_rate"])

    best_score = _dev_score(init_dev)
    print(
        f"[{log_name} {tag_name}] init dev: A1={init_dev['act1_clear_rate']*100:4.1f}% "
        f"A2={init_dev['act2_clear_rate']*100:4.1f}% V={init_dev['victory_rate']*100:4.1f}% "
        f"flr={init_dev['avg_total_floor']:.2f} deck={init_dev['avg_deck_size']:.1f} to={init_dev['timeouts']}"
    )

    config = {
        "stage": "stage7f-cycle6-macro",
        "init_mode": init_mode,
        "seed": seed,
        "combat_pkg": str(combat_pkg.resolve().relative_to(ROOT)),
        "init_ckpt": str(init_ckpt.resolve().relative_to(ROOT)),
        "total_timesteps": total_timesteps,
        "num_envs": num_envs,
        "lr": lr,
        "ent_start": ent_start,
        "ent_end": ent_end,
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

    _log({"step": 0, **{k: init_dev[k] for k in ("act1_clear_rate", "act2_clear_rate", "victory_rate", "avg_total_floor", "timeouts")}})
    vec = VectorCycle6MacroEnv(combat_pkg=combat_pkg, num_envs=num_envs, seed=seed, env_cls=env_cls)
    obs = vec.reset()
    t0 = time.perf_counter()
    global_step = 0
    recent_v: list[float] = []
    recent_a2: list[float] = []

    try:
        for upd in range(1, num_updates + 1):
            frac = 1.0 - (upd - 1) / max(1, num_updates)
            for pg in opt.param_groups:
                pg["lr"] = max(1.5e-5, lr * frac)
            cur_ent = ent_end + (ent_start - ent_end) * frac

            buf_obs = {k: np.zeros((num_steps, num_envs) + obs[k].shape[1:], dtype=obs[k].dtype) for k in MACRO_OBS_KEYS}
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
                    logits, vals = model.forward_dict({k: torch.from_numpy(obs[k]) for k in MACRO_OBS_KEYS})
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
                _, next_val = model.forward_dict({k: torch.from_numpy(obs[k]) for k in MACRO_OBS_KEYS})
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
            approx_kl, ent_val = 0.0, 0.0
            for _epoch in range(4):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = b_inds[start : start + minibatch_size]
                    new_logits, new_val = model.forward_dict({k: b_obs[k][mb] for k in MACRO_OBS_KEYS})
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
                dev_rep = eval_7f_macro_split(model, dev_seeds, combat_pkg, num_workers=eval_workers)
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = _dev_score(dev_rep)
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                _log({"step": global_step, "upd": upd, "best": bool(tag), "kl": approx_kl, "ent": ent_val, "ev": ev,
                      **{k: dev_rep[k] for k in ("act1_clear_rate", "act2_clear_rate", "victory_rate", "avg_total_floor", "avg_deck_size", "timeouts")}})
                tr_v = float(np.mean(recent_v)) if recent_v else 0.0
                tr_a2 = float(np.mean(recent_a2)) if recent_a2 else 0.0
                print(
                    f"[{log_name} {tag_name}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| tr(A2={tr_a2*100:4.1f}% V={tr_v*100:4.1f}%) "
                    f"| dev(A1={dev_rep['act1_clear_rate']*100:4.1f}% A2={dev_rep['act2_clear_rate']*100:4.1f}% "
                    f"V={dev_rep['victory_rate']*100:4.1f}% flr={dev_rep['avg_total_floor']:5.2f} "
                    f"deck={dev_rep['avg_deck_size']:4.1f} to={dev_rep['timeouts']}) "
                    f"| kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}",
                    flush=True,
                )
    finally:
        vec.close()

    final_dev = eval_7f_macro_split(model, dev_seeds, combat_pkg, num_workers=eval_workers)
    save_ckpt(out_dir / "last.pt", final_dev, global_step)
    print(
        f"[{log_name} {tag_name}] DONE best dev: V={best_score[1]*100:.1f}% "
        f"A2={best_score[2]*100:.1f}% comp={best_score[0]:.3f}",
        flush=True,
    )
    return {
        "best_composite": best_score[0],
        "best_dev_victory": best_score[1],
        "best_dev_act2": best_score[2],
        "best_ckpt": str(out_dir / "best.pt"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-mode", choices=["from_7e", "from_7d"], default="from_7e")
    ap.add_argument("--timesteps", type=int, default=320000)
    ap.add_argument("--num-envs", type=int, default=10)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--ent-start", type=float, default=0.040)
    ap.add_argument("--combat-pkg", type=Path, default=ROOT / "experiments" / "stage7e_combat_package")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--export-ckpt", type=Path, default=None)
    args = ap.parse_args()
    if args.export_ckpt is not None:
        export_7f_macro_onnx(args.export_ckpt)
        return
    train_7f_macro(
        seed=args.seed,
        init_mode=args.init_mode,
        resume_ckpt=args.resume,
        combat_pkg=args.combat_pkg,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        eval_workers=args.eval_workers,
        lr=args.lr,
        ent_start=args.ent_start,
    )


if __name__ == "__main__":
    main()
