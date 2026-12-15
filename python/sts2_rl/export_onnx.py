"""Export CandidateActorCritic to an ONNX model package with parity tests & latency benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .encoder import CombatEncoder
from .env import STS2CombatEnv
from .eval import save_json
from .model import OnnxExportWrapper
from .protocol import ROOT, load_protocol, load_seeds
from .train_ppo import load_model_from_checkpoint


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_test_snapshots(
    n_snapshots: int = 120,
) -> list[dict[str, Any]]:
    """Collect diverse deterministic combat snapshots from the dev split for cross-runtime parity."""
    protocol = load_protocol()
    seeds_data = load_seeds()
    dev_cases = seeds_data["dev"]
    env = STS2CombatEnv(encounters=protocol.seen_encounters, obs_mode="dict", protocol=protocol)
    snapshots: list[dict[str, Any]] = []
    try:
        for case in dev_cases:
            if len(snapshots) >= n_snapshots:
                break
            obs, _ = env.reset(
                options={"combat_seed": int(case["seed"]), "encounter": str(case["encounter"])}
            )
            for step_i in range(4):
                if len(snapshots) >= n_snapshots:
                    break
                if env.raw_state["status"] != "play":
                    break
                snapshots.append(
                    {
                        "seed": int(case["seed"]),
                        "encounter": str(case["encounter"]),
                        "raw_state": json.loads(json.dumps(env.raw_state)),
                        "state_vec": obs["state"].copy(),
                        "action_feats": obs["action_feats"].copy(),
                        "action_mask": obs["action_mask"].astype(bool).copy(),
                    }
                )
                # Take deterministic first valid action to advance combat state
                valid = np.flatnonzero(obs["action_mask"])
                obs, _, term, trunc, _ = env.step(int(valid[step_i % len(valid)]))
                if term or trunc:
                    break
    finally:
        env.close()
    return snapshots


def export_model_package(
    checkpoint_path: Path,
    out_dir: Path,
    n_test_snapshots: int = 120,
) -> dict[str, Any]:
    protocol = load_protocol()
    encoder = CombatEncoder(protocol)
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device="cpu")
    wrapper = OnnxExportWrapper(model).eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    dummy_s = torch.zeros(1, encoder.state_dim, dtype=torch.float32)
    dummy_af = torch.zeros(1, encoder.max_actions, encoder.action_feat_dim, dtype=torch.float32)
    dummy_mask = torch.ones(1, encoder.max_actions, dtype=torch.bool)

    torch.onnx.export(
        wrapper,
        (dummy_s, dummy_af, dummy_mask),
        str(onnx_path),
        input_names=["state_vec", "action_feats", "action_mask"],
        output_names=["logits", "probs", "value"],
        dynamic_axes={
            "state_vec": {0: "batch"},
            "action_feats": {0: "batch"},
            "action_mask": {0: "batch"},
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
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Parity & latency test across real snapshots
    snapshots = collect_test_snapshots(n_test_snapshots)
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    max_val_diff = 0.0
    top1_matches = 0
    top3_matches = 0
    latencies_ms: list[float] = []
    exported_cases: list[dict[str, Any]] = []

    # Warmup ORT
    for _ in range(10):
        session.run(
            None,
            {
                "state_vec": snapshots[0]["state_vec"][None, :],
                "action_feats": snapshots[0]["action_feats"][None, :],
                "action_mask": snapshots[0]["action_mask"][None, :],
            },
        )

    for idx, snap in enumerate(snapshots):
        sv = snap["state_vec"][None, :]
        af = snap["action_feats"][None, :]
        mk = snap["action_mask"][None, :]

        with torch.no_grad():
            pt_logits, pt_probs, pt_val = wrapper(
                torch.from_numpy(sv), torch.from_numpy(af), torch.from_numpy(mk)
            )
            pt_logits_np = pt_logits.numpy()[0]
            pt_probs_np = pt_probs.numpy()[0]
            pt_val_f = float(pt_val.numpy()[0])

        t0 = time.perf_counter()
        ort_logits_np, ort_probs_np, ort_val_np = session.run(
            None, {"state_vec": sv, "action_feats": af, "action_mask": mk}
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ort_logits_np = ort_logits_np[0]
        ort_probs_np = ort_probs_np[0]
        ort_val_f = float(ort_val_np[0])

        valid = np.flatnonzero(snap["action_mask"])
        max_logit_diff = max(
            max_logit_diff, float(np.max(np.abs(pt_logits_np[valid] - ort_logits_np[valid])))
        )
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_probs_np - ort_probs_np))))
        max_val_diff = max(max_val_diff, abs(pt_val_f - ort_val_f))

        pt_rank = sorted(valid.tolist(), key=lambda i: float(pt_probs_np[i]), reverse=True)
        ort_rank = sorted(valid.tolist(), key=lambda i: float(ort_probs_np[i]), reverse=True)
        if pt_rank[0] == ort_rank[0]:
            top1_matches += 1
        if pt_rank[:3] == ort_rank[:3]:
            top3_matches += 1

        # Store 25 compact cross-language reference snapshots in test_cases.json
        if idx < 25:
            exported_cases.append(
                {
                    "case_id": idx,
                    "seed": snap["seed"],
                    "encounter": snap["encounter"],
                    "raw_state": snap["raw_state"],
                    "expected_top3": [
                        {"action_index": i, "prob": float(pt_probs_np[i])} for i in pt_rank[:3]
                    ],
                    "expected_value": pt_val_f,
                }
            )

    assert max_prob_diff < 1e-4, f"ONNX prob parity failed: {max_prob_diff}"
    assert max_val_diff < 1e-4, f"ONNX value parity failed: {max_val_diff}"

    parity = {
        "n_snapshots": len(snapshots),
        "max_valid_logit_abs_diff": max_logit_diff,
        "max_prob_abs_diff": max_prob_diff,
        "max_value_abs_diff": max_val_diff,
        "top1_match_rate": top1_matches / len(snapshots),
        "top3_match_rate": top3_matches / len(snapshots),
        "ort_cpu_latency_ms_p50": float(np.percentile(latencies_ms, 50)),
        "ort_cpu_latency_ms_p95": float(np.percentile(latencies_ms, 95)),
    }

    manifest = {
        "protocol_version": protocol.protocol_version,
        "game_version": protocol.game_version,
        "character": protocol.raw["character"],
        "ascension": protocol.raw["ascension"],
        "act": protocol.raw["act"],
        "supported_encounters": list(protocol.seen_encounters),
        "onnx_file": "model.onnx",
        "onnx_sha256": sha256_file(onnx_path),
        "tensor_spec": encoder.tensor_spec(),
        "vocab": protocol.raw["vocab"],
        "normalization": protocol.raw["normalization"],
        "card_base_stats": protocol.raw["card_base_stats"],
        "source_checkpoint": str(checkpoint_path),
        "training_config": ckpt.get("config", {}),
        "training_metrics": ckpt.get("metrics", {}),
        "git_commit": ckpt.get("git_commit", "unknown"),
        "onnx_parity": parity,
    }

    save_json(manifest, out_dir / "manifest.json")
    save_json({"cases": exported_cases}, out_dir / "test_cases.json")
    print(f"Exported ONNX model package to {out_dir}")
    print("ONNX parity & latency:", json.dumps(parity, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained PPO checkpoint to ONNX model package.")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "model_package")
    ap.add_argument("--snapshots", type=int, default=120)
    args = ap.parse_args()
    export_model_package(args.checkpoint, args.out_dir, n_test_snapshots=args.snapshots)


if __name__ == "__main__":
    main()
