"""Stage 3 cross-language parity golden-set generator (120 snapshots) & live loopback streamer."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import socket
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from .eval import save_json
from .protocol import CONTRACTS_DIR, ROOT
from .stage2.encoder import Stage2Encoder
from .stage2.env import OBS_KEYS, Stage2CombatEnv
from .stage2.protocol import load_stage2_protocol, load_stage2_seeds

PARITY_PATH = CONTRACTS_DIR / "stage2_parity_120.json"


def _b64_array(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def export_parity_golden(
    package_dir: Path = ROOT / "experiments" / "stage2_model_package",
    out_path: Path = PARITY_PATH,
    target_total: int = 120,
    min_decisions: int = 12,
) -> dict[str, Any]:
    """Generate 120 real Stage 2 snapshots with exact bit-level tensors and ORT outputs."""
    protocol = load_stage2_protocol()
    encoder = Stage2Encoder(protocol)
    seeds = load_stage2_seeds()
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    onnx_path = package_dir / manifest["onnx_file"]

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    play_snaps: list[dict[str, Any]] = []
    decision_snaps: list[dict[str, Any]] = []
    env = Stage2CombatEnv(protocol=protocol)

    try:
        # Walk dev + test cases to guarantee rich coverage of Monsters, Elites, Bosses, potions & Decision prompts
        pool = list(seeds["dev"]) + list(seeds["test"])
        for case in pool:
            if len(decision_snaps) >= min_decisions and len(play_snaps) >= (target_total - min_decisions):
                break
            obs, _ = env.reset(case=case)
            for step_i in range(20):
                st = env.raw_state["status"]
                if st not in ("play", "decision"):
                    break
                want_dec = st == "decision" and len(decision_snaps) < min_decisions
                want_play = st == "play" and len(play_snaps) < (target_total - min_decisions) and step_i in (0, 2, 5)
                if want_dec or want_play:
                    feed = {k: obs[k][None, :] for k in OBS_KEYS}
                    ort_l, ort_p, ort_v = session.run(None, feed)
                    probs = ort_p[0]
                    logits = ort_l[0]
                    val = float(ort_v[0])
                    valid = np.flatnonzero(obs["action_mask"]).tolist()
                    ranked = sorted(valid, key=lambda i: float(probs[i]), reverse=True)
                    near_tie = len(ranked) >= 2 and abs(float(probs[ranked[0]]) - float(probs[ranked[1]])) < 1e-3

                    rec = {
                        "seed": int(case["seed"]),
                        "encounter": str(case["encounter"]),
                        "room": str(case["room"]),
                        "status": st,
                        "raw_state": json.loads(json.dumps(env.raw_state)),
                        "tensors_b64": {k: _b64_array(obs[k]) for k in OBS_KEYS},
                        "expected": {
                            "valid_indices": valid,
                            "logits_valid": [float(logits[i]) for i in valid],
                            "probs_valid": [float(probs[i]) for i in valid],
                            "value": val,
                            "top3": [{"action_index": i, "prob": float(probs[i])} for i in ranked[:3]],
                            "near_tie": near_tie,
                        },
                    }
                    if want_dec:
                        decision_snaps.append(rec)
                    else:
                        play_snaps.append(rec)

                # Step using ORT greedy policy so trajectories reach realistic Decision prompts & mid-combat turns
                feed = {k: obs[k][None, :] for k in OBS_KEYS}
                ort_l, _, _ = session.run(None, feed)
                best_act = int(np.argmax(ort_l[0]))
                obs, _, term, trunc, _ = env.step(best_act)
                if term or trunc:
                    break
    finally:
        env.close()

    cases_out = play_snaps[: target_total - len(decision_snaps)] + decision_snaps
    for idx, c in enumerate(cases_out):
        c["case_id"] = idx

    payload = {
        "protocol_version": protocol.protocol_version,
        "stage": "stage2-complex-combat",
        "game_version": protocol.game_version,
        "onnx_sha256": manifest["onnx_sha256"],
        "tensor_spec": encoder.tensor_spec(),
        "total_cases": len(cases_out),
        "decision_cases": sum(1 for c in cases_out if c["status"] == "decision"),
        "play_cases": sum(1 for c in cases_out if c["status"] == "play"),
        "near_tie_cases": sum(1 for c in cases_out if c["expected"]["near_tie"]),
        "cases": cases_out,
    }
    save_json(payload, out_path)
    print(
        f"Wrote {out_path}: total={payload['total_cases']} "
        f"(play={payload['play_cases']}, decision={payload['decision_cases']}, "
        f"near_ties={payload['near_tie_cases']})"
    )
    return payload


def stream_live_demo(
    host: str = "127.0.0.1",
    port: int = 47221,
    seed: int = 20365,
    delay_s: float = 0.25,
    test_reconnect: bool = False,
) -> None:
    """Stream real Stage 2 combat snapshots over loopback NDJSON TCP to STS2Companion."""
    protocol = load_stage2_protocol()
    seeds = load_stage2_seeds()
    case = next((c for c in seeds["test"] if c["seed"] == seed), seeds["test"][0])

    env = Stage2CombatEnv(protocol=protocol)
    try:
        obs, _ = env.reset(case=case)
        sock = socket.create_connection((host, port), timeout=5.0)
        f_out = sock.makefile("w", encoding="utf-8")
        f_in = sock.makefile("r", encoding="utf-8")

        step = 0
        while True:
            state = env.raw_state
            msg = json.dumps({"event": "snapshot", "payload": state})
            f_out.write(msg + "\n")
            f_out.flush()
            resp_line = f_in.readline()
            if not resp_line:
                raise RuntimeError("companion closed connection")
            resp = json.loads(resp_line)
            top = resp.get("top3", [])
            top_str = f"#{top[0]['action_index']} ({top[0]['preference']*100:.1f}%) {top[0]['label']}" if top else resp.get("status")
            print(f"[stream step={step:2d} snap={state['snapshot_id']:2d}] companion -> {top_str} ({resp.get('latency_ms', 0):.3f} ms)")

            if state["status"] not in ("play", "decision"):
                break

            # Simulate disconnect & reconnect mid-combat if requested
            if test_reconnect and step == 3:
                print("[stream] simulating Mod disconnect & reconnect...")
                f_out.close()
                f_in.close()
                sock.close()
                time.sleep(0.15)
                sock = socket.create_connection((host, port), timeout=5.0)
                f_out = sock.makefile("w", encoding="utf-8")
                f_in = sock.makefile("r", encoding="utf-8")
                print("[stream] reconnected successfully!")

            # Follow companion's #1 recommendation (purely for live demo playback)
            best_act = int(top[0]["action_index"])
            # Emit clear immediately upon player action (mirrors Mod behavior)
            f_out.write(json.dumps({"event": "clear", "reason": "player_acted"}) + "\n")
            f_out.flush()
            _ = f_in.readline()

            obs, _, term, trunc, _ = env.step(best_act)
            step += 1
            if delay_s > 0:
                time.sleep(delay_s)
            if term or trunc:
                # Send terminal state so companion clears advice cleanly
                f_out.write(json.dumps({"event": "snapshot", "payload": env.raw_state}) + "\n")
                f_out.flush()
                term_resp = json.loads(f_in.readline())
                print(f"[stream] combat ended: {env.raw_state['status']} -> companion status={term_resp.get('status')}")
                break

        f_out.close()
        f_in.close()
        sock.close()
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3 parity exporter & live TCP streamer.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_exp = sub.add_parser("export-parity")
    p_exp.add_argument("--total", type=int, default=120)
    p_exp.add_argument("--min-decisions", type=int, default=12)

    p_str = sub.add_parser("stream-demo")
    p_str.add_argument("--host", default="127.0.0.1")
    p_str.add_argument("--port", type=int, default=47221)
    p_str.add_argument("--seed", type=int, default=20365)
    p_str.add_argument("--delay", type=float, default=0.0)
    p_str.add_argument("--test-reconnect", action="store_true")

    args = ap.parse_args()
    if args.cmd == "export-parity":
        export_parity_golden(target_total=args.total, min_decisions=args.min_decisions)
    elif args.cmd == "stream-demo":
        stream_live_demo(
            host=args.host,
            port=args.port,
            seed=args.seed,
            delay_s=args.delay,
            test_reconnect=args.test_reconnect,
        )


if __name__ == "__main__":
    main()
