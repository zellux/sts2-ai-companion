"""Cycle 5 (Stage 7E) Part 1: Zero-Blindspot Combat v4 (Full 305-Relic, 125-Power, 178-Card Vocab).

Expands Stage 7D Combat v3 via exact zero-loss Net2Wider transfer into `contracts/stage7e_protocol.json`,
harvests real Act 2/3 fights from Stage 7D runs, fine-tunes with Boss-focused curriculum, and exports
`experiments/stage7e_combat_package/model.onnx`.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random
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
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage2.model import Stage2OnnxWrapper
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from .protocol_7e import (
    STAGE7E_PROTOCOL_PATH,
    expand_7d_to_7e_combat_weights,
    load_or_build_7e_protocol,
)
from .train_7a_combat import eval_multiact_cases, load_or_build_7a_seeds
from .train_7d_combat import VectorBossFocusedCombatEnv, _boss_dev_score
from .train_7d_macro import DeckQuality7DOnnxMacroPolicy


def harvest_7d_real_combats(protocol, valid_encounters: set[str], n_runs: int = 160, num_workers: int = 6):
    from concurrent.futures import ThreadPoolExecutor

    valid_cards = set(protocol.card_to_idx.keys())
    valid_relics = set(protocol.relic_to_idx.keys())
    valid_potions = set(protocol.potion_to_idx.keys())
    seeds = [f"S7EHARV{i}" for i in range(n_runs)]
    buckets = [seeds[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[str]):
        cp = Stage2OnnxCombatPolicy(package_dir=ROOT / "experiments" / "stage7d_combat_package", conserve_potions=True)
        mp = DeckQuality7DOnnxMacroPolicy(package_dir=ROOT / "experiments" / "stage7d_macro_package")
        normal_found, hard_found = [], []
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
                                    if ck.get("kind") in valid_cards and ck.get("kind") != "MadScience"
                                ]
                                relics = [rk["kind"] for rk in st.get("relics", []) if rk.get("kind") in valid_relics]
                                potions = [pk["kind"] for pk in c.get("potions", []) if pk.get("kind") in valid_potions]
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

    all_n, all_h = [], []
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for nf, hf in pool.map(worker, buckets):
            all_n.extend(nf)
            all_h.extend(hf)
    return all_n, all_h


def export_7e_combat_onnx(
    checkpoint_path: Path,
    out_dir: Path = ROOT / "experiments" / "stage7e_combat_package",
    n_snapshots: int = 120,
) -> dict[str, Any]:
    from .export_7c import load_7c_combat_checkpoint

    protocol = load_or_build_7e_protocol()
    encoder = Stage2Encoder(protocol)
    model, ckpt = load_7c_combat_checkpoint(checkpoint_path)
    wrapper = Stage2OnnxWrapper(model).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    seeds_doc = load_or_build_7a_seeds()
    snaps: list[dict[str, Any]] = []
    with Combat() as eng:
        for case in seeds_doc["dev"]:
            if len(snaps) >= n_snapshots:
                break
            st = eng.reset(
                seed=case["seed"],
                encounter=case["encounter"],
                hp=case["hp"],
                max_hp=case["max_hp"],
                max_energy=case.get("max_energy", 3),
                deck=case["deck"],
                relics=case["relics"],
                potions=case["potions"],
            )
            for step_i in range(4):
                if len(snaps) >= n_snapshots:
                    break
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                obs = encoder.encode(st, validate=False)
                snaps.append({"obs": obs})
                valid = np.flatnonzero(obs["action_mask"])
                st = eng.step(int(valid[step_i % len(valid)]))

    sample_obs = snaps[0]["obs"]
    torch.onnx.export(
        wrapper,
        tuple(torch.from_numpy(sample_obs[k]).unsqueeze(0) for k in OBS_KEYS),
        str(onnx_path),
        input_names=list(OBS_KEYS),
        output_names=["logits", "probs", "value"],
        dynamic_axes={k: {0: "batch"} for k in list(OBS_KEYS) + ["logits", "probs", "value"]},
        opset_version=18,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(10):
        session.run(None, {k: sample_obs[k][None, :] for k in OBS_KEYS})

    max_prob_diff, max_val_diff = 0.0, 0.0
    top1_ok, top3_ok = 0, 0
    lat_ms: list[float] = []
    for snap in snaps:
        obs = snap["obs"]
        with torch.no_grad():
            _, pt_p, pt_v = wrapper(*[torch.from_numpy(obs[k]).unsqueeze(0) for k in OBS_KEYS])
            pt_p_np, pt_v_f = pt_p.numpy()[0], float(pt_v.numpy()[0])
        t0 = time.perf_counter()
        _, ort_p, ort_v = session.run(None, {k: obs[k][None, :] for k in OBS_KEYS})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        ort_p_np = ort_p[0]
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_p_np - ort_p_np))))
        max_val_diff = max(max_val_diff, abs(pt_v_f - float(ort_v[0])))
        valid = np.flatnonzero(obs["action_mask"])
        pt_rank = sorted(valid.tolist(), key=lambda i: float(pt_p_np[i]), reverse=True)
        ort_rank = sorted(valid.tolist(), key=lambda i: float(ort_p_np[i]), reverse=True)
        if pt_rank[0] == ort_rank[0]:
            top1_ok += 1
        if pt_rank[:3] == ort_rank[:3]:
            top3_ok += 1

    assert max_prob_diff < 1e-4 and max_val_diff < 1e-4
    parity = {
        "n_snapshots": len(snaps),
        "max_prob_abs_diff": max_prob_diff,
        "max_value_abs_diff": max_val_diff,
        "top1_match_rate": top1_ok / len(snaps),
        "top3_match_rate": top3_ok / len(snaps),
        "ort_cpu_latency_ms_p50": float(np.percentile(lat_ms, 50)),
        "ort_cpu_latency_ms_p95": float(np.percentile(lat_ms, 95)),
    }
    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    manifest = {
        "protocol_version": "stage7e-combat-v4",
        "protocol_file": str(STAGE7E_PROTOCOL_PATH.relative_to(ROOT)),
        "stage": "stage7e-zero-blindspot-combat-v4",
        "game_version": protocol.game_version,
        "character": "Ironclad",
        "ascension": 0,
        "act": "ALL_3_ACTS",
        "num_relics": len(protocol.relic_to_idx),
        "num_powers": len(protocol.power_to_idx),
        "num_cards": len(protocol.card_to_idx),
        "onnx_file": "model.onnx",
        "onnx_sha256": sha256,
        "tensor_spec": encoder.tensor_spec(),
        "input_names": list(OBS_KEYS),
        "source_checkpoint": str(checkpoint_path.resolve().relative_to(ROOT)),
        "training_config": ckpt.get("config", {}),
        "dev_metrics": ckpt.get("dev_metrics", {}),
        "onnx_parity": parity,
    }
    save_json(manifest, out_dir / "manifest.json")
    print(
        f"Exported 7E Combat v4 ONNX to {out_dir} ({onnx_path.stat().st_size / 1024:.0f} KB, "
        f"top3={top3_ok}/{len(snaps)}, p95={parity['ort_cpu_latency_ms_p95']:.3f} ms)"
    )
    return manifest


def train_7e_combat(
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
    init_ckpt: Path = ROOT / "experiments" / "stage7d_combat" / "seed_1" / "best.pt",
) -> dict[str, Any]:
    protocol = load_or_build_7e_protocol()
    seeds_doc = load_or_build_7a_seeds()
    by_act = seeds_doc["by_act"]
    dev_cases = seeds_doc["dev"]

    valid_encounters = {
        enc_id for act_rooms in by_act.values() for pool in act_rooms.values() for enc_id in pool
    }
    harv_norm, harv_hard = harvest_7d_real_combats(protocol, valid_encounters, n_runs=160, num_workers=6)
    print(
        f"[7E-Combat s={seed}] vocab relics={len(protocol.relic_to_idx)}, powers={len(protocol.power_to_idx)}, "
        f"cards={len(protocol.card_to_idx)} | harvested 7D starts: norm={len(harv_norm)}, hard={len(harv_hard)}"
    )

    out_dir = ROOT / "experiments" / "stage7e_combat" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, spec, cfg_in = expand_7d_to_7e_combat_weights(init_ckpt, protocol)
    init_dev = eval_multiact_cases(model, dev_cases, protocol)
    init_b23 = [r for r in init_dev.get("rows", []) if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
    init_b23_wr = sum(1 for r in init_b23 if r["won"]) / max(1, len(init_b23))
    print(
        f"[7E-Combat s={seed}] step-0 Net2Wider dev: ALL={init_dev['win_rate']*100:5.1f}% "
        f"(A1={init_dev['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
        f"A2={init_dev['by_act']['HIVE']['win_rate']*100:5.1f}% "
        f"A3={init_dev['by_act']['GLORY']['win_rate']*100:5.1f}% "
        f"B23={init_b23_wr*100:4.1f}%) hpL={init_dev['avg_hp_loss_on_win']:4.1f}"
    )

    config = {
        "stage": "stage7e-zero-blindspot-combat-v4",
        "seed": seed,
        "init_ckpt": str(init_ckpt.relative_to(ROOT)),
        "num_relics": len(protocol.relic_to_idx),
        "num_powers": len(protocol.power_to_idx),
        "num_cards": len(protocol.card_to_idx),
        "total_timesteps": total_timesteps,
        "lr": lr,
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

    best_score = _boss_dev_score(init_dev)
    save_ckpt(out_dir / "best.pt", init_dev, 0)

    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 8

    vec = VectorBossFocusedCombatEnv(num_envs, protocol, by_act, harv_norm, harv_hard, seed=750 + seed)
    obs = vec.reset()
    t0 = time.perf_counter()
    global_step = 0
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
                b23 = [r for r in dev_rep.get("rows", []) if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
                b23_wr = sum(1 for r in b23 if r["won"]) / max(1, len(b23))
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = _boss_dev_score(dev_rep)
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                print(
                    f"[7E-Combat s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| dev ALL={dev_rep['win_rate']*100:5.1f}% "
                    f"(A1={dev_rep['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
                    f"A2={dev_rep['by_act']['HIVE']['win_rate']*100:5.1f}% "
                    f"A3={dev_rep['by_act']['GLORY']['win_rate']*100:5.1f}% "
                    f"B23={b23_wr*100:4.1f}%) hpL={dev_rep['avg_hp_loss_on_win']:4.1f} "
                    f"| kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}"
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
    args = ap.parse_args()
    train_7e_combat(seed=args.seed, total_timesteps=args.timesteps)


if __name__ == "__main__":
    main()
