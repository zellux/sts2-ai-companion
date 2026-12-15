"""Export Stage 5 MacroCandidateActorCritic to ONNX with 120-snapshot parity & latency check."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import MACRO_OBS_KEYS, MAX_MACRO_ACTIONS, MacroEncoder, load_stage4_seeds
from .model import MacroCandidateActorCritic


class MacroOnnxWrapper(nn.Module):
    def __init__(self, core: MacroCandidateActorCritic):
        super().__init__()
        self.core = core

    def forward(
        self,
        state_vec: torch.Tensor,
        relic_ids: torch.Tensor,
        potion_ids: torch.Tensor,
        action_card_ids: torch.Tensor,
        action_relic_ids: torch.Tensor,
        action_potion_ids: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ):
        logits, value = self.core(
            state_vec,
            relic_ids,
            potion_ids,
            action_card_ids,
            action_relic_ids,
            action_potion_ids,
            action_feats,
            action_mask,
        )
        probs = torch.softmax(logits, dim=-1)
        return logits, probs, value


def export_macro_onnx(
    ckpt_path: Path,
    out_dir: Path = ROOT / "experiments" / "stage5_macro_package",
    n_snapshots: int = 120,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = ckpt["spec"]
    core = MacroCandidateActorCritic(spec)
    core.load_state_dict(ckpt["model_state_dict"])
    core.eval()
    wrapper = MacroOnnxWrapper(core).eval()
    rl_phases = frozenset(ckpt["config"]["rl_phases"])

    # Dummy inputs for ONNX export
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
    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

    # Collect 120 real macro snapshots from dev runs for PyTorch vs ORT parity
    enc = MacroEncoder()
    cp = Stage2OnnxCombatPolicy(package_dir=ROOT / "experiments" / "stage4_combat_package", conserve_potions=True)
    mp = HeuristicMacroPolicy()
    seeds = load_stage4_seeds()["dev"]
    snaps: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
    with Combat() as eng:
        for sd in seeds:
            if len(snaps) >= n_snapshots:
                break
            st = eng.run_reset(sd, character="Ironclad", ascension=0, act1="Overgrowth")
            for _ in range(2200):
                if len(snaps) >= n_snapshots:
                    break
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
                    if ph in rl_phases and 1 < len(acts) <= MAX_MACRO_ACTIONS:
                        snaps.append((st, enc.encode(st)))
                    st = eng.run_step(mp.act(st))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Warmup
    for _ in range(10):
        feed = {k: snaps[0][1][k][None, :] for k in MACRO_OBS_KEYS}
        sess.run(None, feed)

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    max_val_diff = 0.0
    top1_ok = 0
    top3_ok = 0
    lat_ms: list[float] = []
    test_cases = []

    for idx, (raw, obs) in enumerate(snaps):
        feed = {k: obs[k][None, :] for k in MACRO_OBS_KEYS}
        t0 = time.perf_counter()
        ort_l, ort_p, ort_v = sess.run(None, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        with torch.no_grad():
            pt_args = [torch.from_numpy(obs[k]).unsqueeze(0) for k in MACRO_OBS_KEYS]
            pt_l, pt_p, pt_v = wrapper(*pt_args)
            pt_l = pt_l[0].numpy()
            pt_p = pt_p[0].numpy()
            pt_v = float(pt_v[0].item())

        valid = np.flatnonzero(obs["action_mask"]).tolist()
        ol = ort_l[0]
        op = ort_p[0]
        ov = float(ort_v[0])
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(ol[valid] - pt_l[valid]))))
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(op[valid] - pt_p[valid]))))
        max_val_diff = max(max_val_diff, abs(ov - pt_v))

        r_ort = sorted(valid, key=lambda i: float(op[i]), reverse=True)
        r_pt = sorted(valid, key=lambda i: float(pt_p[i]), reverse=True)
        if r_ort[0] == r_pt[0]:
            top1_ok += 1
        if r_ort[:3] == r_pt[:3]:
            top3_ok += 1

        if idx < 20:
            test_cases.append(
                {
                    "case_id": idx,
                    "phase": raw["phase"],
                    "floor": raw["total_floor"],
                    "valid_indices": valid,
                    "top3": [{"action_index": i, "prob": float(op[i])} for i in r_ort[:3]],
                    "value": ov,
                }
            )

    parity = {
        "n_snapshots": len(snaps),
        "max_valid_logit_abs_diff": max_logit_diff,
        "max_prob_abs_diff": max_prob_diff,
        "max_value_abs_diff": max_val_diff,
        "top1_match_rate": top1_ok / max(1, len(snaps)),
        "top3_match_rate": top3_ok / max(1, len(snaps)),
        "ort_cpu_latency_ms_p50": float(np.percentile(lat_ms, 50)),
        "ort_cpu_latency_ms_p95": float(np.percentile(lat_ms, 95)),
    }
    manifest = {
        "protocol_version": "run-v1",
        "stage": "stage5-macro-rl",
        "game_version": "sts2-0.111.0",
        "character": "Ironclad",
        "ascension": 0,
        "act": "OVERGROWTH",
        "onnx_file": "model.onnx",
        "onnx_sha256": sha256,
        "tensor_spec": spec,
        "input_names": list(MACRO_OBS_KEYS),
        "source_checkpoint": str(ckpt_path.resolve().relative_to(ROOT)),
        "training_config": ckpt["config"],
        "dev_metrics": ckpt.get("dev_metrics", {}),
        "onnx_parity": parity,
    }
    save_json(manifest, out_dir / "manifest.json")
    save_json({"cases": test_cases}, out_dir / "test_cases.json")
    print(f"Exported Macro ONNX to {out_dir} ({onnx_path.stat().st_size / 1024:.0f} KB, sha256={sha256[:12]})")
    print("Parity & latency:", json.dumps(parity, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "stage5_macro_package")
    args = ap.parse_args()
    export_macro_onnx(args.checkpoint, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
