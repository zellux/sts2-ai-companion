"""Export Stage 2 SetCandidateActorCritic to an ONNX model package with parity & latency checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ..eval import save_json
from ..export_onnx import sha256_file
from ..protocol import ROOT
from .encoder import Stage2Encoder
from .env import OBS_KEYS, Stage2CombatEnv
from .model import Stage2OnnxWrapper
from .protocol import load_stage2_protocol, load_stage2_seeds
from .train_ppo import load_stage2_checkpoint


def collect_stage2_snapshots(n_snapshots: int = 120) -> list[dict[str, Any]]:
    protocol = load_stage2_protocol()
    seeds = load_stage2_seeds()
    env = Stage2CombatEnv(protocol=protocol)
    snaps: list[dict[str, Any]] = []
    try:
        for case in seeds["dev"]:
            if len(snaps) >= n_snapshots:
                break
            obs, _ = env.reset(case=case)
            for step_i in range(5):
                if len(snaps) >= n_snapshots:
                    break
                if env.raw_state["status"] not in ("play", "decision"):
                    break
                snaps.append(
                    {
                        "seed": int(case["seed"]),
                        "encounter": str(case["encounter"]),
                        "room": str(case["room"]),
                        "raw_state": json.loads(json.dumps(env.raw_state)),
                        "obs": {k: v.copy() for k, v in obs.items()},
                    }
                )
                valid = np.flatnonzero(obs["action_mask"])
                obs, _, term, trunc, _ = env.step(int(valid[step_i % len(valid)]))
                if term or trunc:
                    break
    finally:
        env.close()
    return snaps


def export_stage2_onnx(
    checkpoint_path: Path,
    out_dir: Path,
    n_snapshots: int = 120,
) -> dict[str, Any]:
    protocol = load_stage2_protocol()
    encoder = Stage2Encoder(protocol)
    model, ckpt = load_stage2_checkpoint(checkpoint_path, device="cpu")
    wrapper = Stage2OnnxWrapper(model).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    snaps = collect_stage2_snapshots(n_snapshots)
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

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    # Warmup
    warm_feed = {k: sample_obs[k][None, :] for k in OBS_KEYS}
    for _ in range(10):
        session.run(None, warm_feed)

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    max_val_diff = 0.0
    top1_ok = 0
    top3_ok = 0
    lat_ms: list[float] = []
    exported_cases: list[dict[str, Any]] = []

    for idx, snap in enumerate(snaps):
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

        if idx < 25:
            exported_cases.append(
                {
                    "case_id": idx,
                    "seed": snap["seed"],
                    "encounter": snap["encounter"],
                    "room": snap["room"],
                    "raw_state": snap["raw_state"],
                    "expected_top3": [
                        {"action_index": i, "prob": float(pt_p_np[i])} for i in pt_rank[:3]
                    ],
                    "expected_value": pt_v_f,
                }
            )

    assert max_prob_diff < 1e-4, f"ONNX prob diff too large: {max_prob_diff}"
    assert max_val_diff < 1e-4, f"ONNX val diff too large: {max_val_diff}"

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

    manifest = {
        "protocol_version": protocol.protocol_version,
        "stage": "stage2-complex-combat",
        "game_version": protocol.game_version,
        "character": "Ironclad",
        "ascension": 0,
        "act": "OVERGROWTH",
        "supported_encounters": list(protocol.seen_encounters),
        "onnx_file": "model.onnx",
        "onnx_sha256": sha256_file(onnx_path),
        "tensor_spec": encoder.tensor_spec(),
        "input_names": list(OBS_KEYS),
        "source_checkpoint": str(checkpoint_path),
        "training_config": ckpt.get("config", {}),
        "training_metrics": ckpt.get("metrics", {}),
        "git_commit": ckpt.get("git_commit", "unknown"),
        "onnx_parity": parity,
    }
    save_json(manifest, out_dir / "manifest.json")
    save_json({"cases": exported_cases}, out_dir / "test_cases.json")
    print(f"Exported Stage 2 ONNX model package to {out_dir}")
    print("Stage 2 ONNX parity & latency:", json.dumps(parity, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "stage2_model_package")
    ap.add_argument("--snapshots", type=int, default=120)
    args = ap.parse_args()
    export_stage2_onnx(args.checkpoint, args.out_dir, n_snapshots=args.snapshots)


if __name__ == "__main__":
    main()
