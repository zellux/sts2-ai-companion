"""Interactive/CLI ONNX advisor preview: prints top-3 recommendations from an exported model package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .encoder import CombatEncoder
from .env import STS2CombatEnv
from .protocol import ROOT, load_protocol


def format_action(state: dict, action_index: int) -> str:
    act = state["actions"][action_index]
    if act["type"] == "end":
        return "End Turn"
    card = state["hand"][act["slot"]]
    name = card["kind"]
    if int(card.get("upgraded", 0)) > 0:
        name += "+"
    tgt = act.get("target")
    if tgt is None:
        return f"Play [{act['slot']}] {name} (cost {card['cost']})"
    enemy = next((e for e in state["enemies"] if e["id"] == tgt), None)
    tgt_str = f"{enemy['kind']}#{tgt} (HP {enemy['hp']}/{enemy['max_hp']})" if enemy else f"#{tgt}"
    return f"Play [{act['slot']}] {name} (cost {card['cost']}) -> {tgt_str}"


def run_demo(package_dir: Path, encounter: str, seed: int, max_turns_to_print: int = 8) -> None:
    protocol = load_protocol()
    encoder = CombatEncoder(protocol)
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    onnx_path = package_dir / manifest["onnx_file"]

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    env = STS2CombatEnv(obs_mode="dict", protocol=protocol)
    try:
        obs, _ = env.reset(options={"combat_seed": seed, "encounter": encounter})
        step = 0
        while True:
            state = env.raw_state
            if state["status"] != "play":
                print(
                    f"\n=== Combat {state['status'].upper()} on round {state['round']} | "
                    f"HP {state['player']['hp']}/{state['player']['max_hp']} ==="
                )
                break
            logits, probs, value = session.run(
                None,
                {
                    "state_vec": obs["state"][None, :],
                    "action_feats": obs["action_feats"][None, :],
                    "action_mask": obs["action_mask"].astype(bool)[None, :],
                },
            )
            probs = probs[0]
            valid = np.flatnonzero(obs["action_mask"])
            top3 = sorted(((int(i), float(probs[i])) for i in valid), key=lambda x: x[1], reverse=True)[:3]

            if step < max_turns_to_print:
                p = state["player"]
                enemies_str = ", ".join(
                    f"{e['kind']}#{e['id']}(HP {e['hp']}, blk {e['block']})"
                    for e in state["enemies"]
                    if e["hp"] > 0
                )
                print(
                    f"\n[snap #{state['snapshot_id']} | R{state['round']} | "
                    f"HP {p['hp']}/{p['max_hp']} Blk {p['block']} E {state['energy']}] {enemies_str}"
                )
                for rank, (a_idx, pref) in enumerate(top3, start=1):
                    print(f"  #{rank} (preference {pref*100:5.1f}%): {format_action(state, a_idx)}")

            best_action = top3[0][0]
            obs, _, term, trunc, _ = env.step(best_action)
            step += 1
            if term or trunc:
                state = env.raw_state
                print(
                    f"\n=== Combat {state['status'].upper()} after {step} decisions (R{state['round']}) | "
                    f"HP {state['player']['hp']}/{state['player']['max_hp']} ==="
                )
                break
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Preview top-3 ONNX Runtime advisor recommendations.")
    ap.add_argument("--package", type=Path, default=ROOT / "experiments" / "model_package")
    ap.add_argument("--encounter", type=str, default="OVERGROWTH_CRAWLERS")
    ap.add_argument("--seed", type=int, default=2009)
    ap.add_argument("--print-steps", type=int, default=8)
    args = ap.parse_args()
    run_demo(args.package, args.encounter, args.seed, max_turns_to_print=args.print_steps)


if __name__ == "__main__":
    main()
