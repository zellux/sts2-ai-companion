"""ONNX exporters for Stage 7C Combat v2 (expanded vocab) and Stage 7C Semantic Macro."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage2.model import SetCandidateActorCritic, Stage2OnnxWrapper
from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage5.export_macro_onnx import MacroOnnxWrapper
from ..stage5.model import MacroCandidateActorCritic
from ..stage6.protocol import load_stage6_seeds
from .protocol_7c import (
    STAGE7C_COMBAT_PROTOCOL_PATH,
    SemanticThreeActMacroEncoder,
    load_or_build_7c_combat_protocol,
)
from .train_7a_combat import load_or_build_7a_seeds


def load_7c_combat_checkpoint(ckpt_path: Path) -> tuple[SetCandidateActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("model_arch") or {
        "spec": ckpt["spec"],
        "card_emb_dim": 24,
        "relic_emb_dim": 16,
        "potion_emb_dim": 16,
        "state_hidden": int(ckpt.get("config", {}).get("state_hidden", 256)),
        "cand_hidden": int(ckpt.get("config", {}).get("cand_hidden", 96)),
    }
    model = SetCandidateActorCritic(
        arch["spec"],
        card_emb_dim=int(arch.get("card_emb_dim", 24)),
        relic_emb_dim=int(arch.get("relic_emb_dim", 16)),
        potion_emb_dim=int(arch.get("potion_emb_dim", 16)),
        state_hidden=int(arch.get("state_hidden", 256)),
        cand_hidden=int(arch.get("cand_hidden", 96)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def export_7c_combat_onnx(
    checkpoint_path: Path,
    out_dir: Path = ROOT / "experiments" / "stage7c_combat_package",
    n_snapshots: int = 120,
) -> dict[str, Any]:
    protocol = load_or_build_7c_combat_protocol()
    encoder = Stage2Encoder(protocol)
    model, ckpt = load_7c_combat_checkpoint(checkpoint_path)
    wrapper = Stage2OnnxWrapper(model).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    # Collect multi-Act (A1 + A2 + A3) snapshots for parity verification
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
                snaps.append({"obs": obs, "n_actions": len(st["actions"])})
                valid = np.flatnonzero(obs["action_mask"])
                st = eng.step(int(valid[step_i % len(valid)]))

    sample_obs = snaps[0]["obs"]
    dummy_inputs = tuple(torch.from_numpy(sample_obs[k]).unsqueeze(0) for k in OBS_KEYS)

    torch.onnx.export(
        wrapper,
        dummy_inputs,
        str(onnx_path),
        input_names=list(OBS_KEYS),
        output_names=["logits", "probs", "value"],
        dynamic_axes={
            **{k: {0: "batch"} for k in OBS_KEYS},
            "logits": {0: "batch"},
            "probs": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=18,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    warm_feed = {k: sample_obs[k][None, :] for k in OBS_KEYS}
    for _ in range(10):
        session.run(None, warm_feed)

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    max_val_diff = 0.0
    top1_ok = 0
    top3_ok = 0
    lat_ms: list[float] = []

    for snap in snaps:
        obs = snap["obs"]
        pt_in = tuple(torch.from_numpy(obs[k]).unsqueeze(0) for k in OBS_KEYS)
        with torch.no_grad():
            pt_l, pt_p, pt_v = wrapper(*pt_in)
            pt_l_np = pt_l.numpy()[0]
            pt_p_np = pt_p.numpy()[0]
            pt_v_f = float(pt_v.numpy()[0])

        feed = {k: obs[k][None, :] for k in OBS_KEYS}
        t0 = time.perf_counter()
        ort_l, ort_p, ort_v = session.run(None, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        ort_l_np = ort_l[0]
        ort_p_np = ort_p[0]
        ort_v_f = float(ort_v[0])

        valid = np.flatnonzero(obs["action_mask"])
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(pt_l_np[valid] - ort_l_np[valid]))))
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_p_np - ort_p_np))))
        max_val_diff = max(max_val_diff, abs(pt_v_f - ort_v_f))

        pt_rank = sorted(valid.tolist(), key=lambda i: float(pt_p_np[i]), reverse=True)
        ort_rank = sorted(valid.tolist(), key=lambda i: float(ort_p_np[i]), reverse=True)
        if pt_rank[0] == ort_rank[0]:
            top1_ok += 1
        if pt_rank[:3] == ort_rank[:3]:
            top3_ok += 1

    assert max_prob_diff < 1e-4, f"7C Combat ONNX prob diff too large: {max_prob_diff}"
    assert max_val_diff < 1e-4, f"7C Combat ONNX val diff too large: {max_val_diff}"

    parity = {
        "n_snapshots": len(snaps),
        "max_valid_logit_abs_diff": max_logit_diff,
        "max_prob_abs_diff": max_prob_diff,
        "max_value_abs_diff": max_val_diff,
        "top1_match_rate": top1_ok / len(snaps),
        "top3_match_rate": top3_ok / len(snaps),
        "ort_cpu_latency_ms_p50": float(np.percentile(lat_ms, 50)),
        "ort_cpu_latency_ms_p95": float(np.percentile(lat_ms, 95)),
    }
    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    manifest = {
        "protocol_version": "stage7c-combat-v2",
        "protocol_file": str(STAGE7C_COMBAT_PROTOCOL_PATH.relative_to(ROOT)),
        "stage": "stage7c-combat-vocab-v2",
        "game_version": protocol.game_version,
        "character": "Ironclad",
        "ascension": 0,
        "act": "ALL_3_ACTS",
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
        f"Exported 7C Combat v2 ONNX to {out_dir} ({onnx_path.stat().st_size / 1024:.0f} KB, "
        f"top3={top3_ok}/{len(snaps)}, p95={parity['ort_cpu_latency_ms_p95']:.3f} ms)"
    )
    return manifest


def load_7c_macro_checkpoint(ckpt_path: Path) -> tuple[MacroCandidateActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = MacroCandidateActorCritic(
        ckpt["spec"],
        state_hidden=int(cfg.get("state_hidden", 224)),
        cand_hidden=int(cfg.get("cand_hidden", 96)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def export_7c_macro_onnx(
    checkpoint_path: Path,
    out_dir: Path = ROOT / "experiments" / "stage7c_macro_package",
    n_snapshots: int = 80,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    core, ckpt = load_7c_macro_checkpoint(checkpoint_path)
    spec = ckpt["spec"]
    wrapper = MacroOnnxWrapper(core).eval()
    enc = SemanticThreeActMacroEncoder()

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

    # Collect real macro decision snapshots (including ? events) for parity check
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
                    acts = st["combat"].get("actions", [])
                    if not acts:
                        break
                    st = eng.run_step(0)
                    continue
                acts = st.get("actions", [])
                if not acts:
                    break
                if 1 < len(acts) <= spec["max_actions"]:
                    snaps.append(enc.encode(st))
                st = eng.run_step(0)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    warm_feed = {k: snaps[0][k][None, :] for k in MACRO_OBS_KEYS}
    for _ in range(10):
        session.run(None, warm_feed)

    max_prob_diff = 0.0
    max_val_diff = 0.0
    top1_ok = 0
    lat_ms: list[float] = []
    for obs in snaps:
        pt_in = tuple(torch.from_numpy(obs[k]).unsqueeze(0) for k in MACRO_OBS_KEYS)
        with torch.no_grad():
            _, pt_p, pt_v = wrapper(*pt_in)
            pt_p_np = pt_p.numpy()[0]
            pt_v_f = float(pt_v.numpy()[0])
        feed = {k: obs[k][None, :] for k in MACRO_OBS_KEYS}
        t0 = time.perf_counter()
        _, ort_p, ort_v = session.run(None, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        ort_p_np = ort_p[0]
        ort_v_f = float(ort_v[0])
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_p_np - ort_p_np))))
        max_val_diff = max(max_val_diff, abs(pt_v_f - ort_v_f))
        if int(np.argmax(pt_p_np)) == int(np.argmax(ort_p_np)):
            top1_ok += 1

    assert max_prob_diff < 1e-4, f"7C Macro ONNX prob diff too large: {max_prob_diff}"
    assert max_val_diff < 1e-4, f"7C Macro ONNX val diff too large: {max_val_diff}"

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
        "protocol_version": "run-v2-semantic-events",
        "stage": "stage7c-semantic-3act-macro",
        "game_version": "sts2-0.111.0",
        "character": "Ironclad",
        "ascension": 0,
        "acts": ["OVERGROWTH", "HIVE", "GLORY"],
        "onnx_file": "model.onnx",
        "onnx_sha256": sha256,
        "tensor_spec": spec,
        "input_names": list(MACRO_OBS_KEYS),
        "source_checkpoint": str(checkpoint_path.resolve().relative_to(ROOT)),
        "training_config": ckpt.get("config", {}),
        "dev_metrics": ckpt.get("dev_metrics", {}),
        "onnx_parity": parity,
    }
    save_json(manifest, out_dir / "manifest.json")
    print(
        f"Exported 7C Semantic Macro ONNX to {out_dir} ({onnx_path.stat().st_size / 1024:.0f} KB, "
        f"top1={top1_ok}/{len(snaps)}, p95={parity['ort_cpu_latency_ms_p95']:.3f} ms)"
    )
    return manifest
