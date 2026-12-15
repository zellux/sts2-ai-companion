"""Deterministic episode replay & failure reproduction CLI (M1 acceptance tool)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .env import STS2CombatEnv, snapshot_digest


def replay_log(log: dict[str, Any], verbose: bool = False) -> dict[str, Any]:
    """Re-execute a saved EpisodeLog and assert step-by-step hash & outcome parity."""
    env = STS2CombatEnv(reward_mode=log.get("reward_mode", "sparse"), obs_mode="dict")
    try:
        env.reset(options={"combat_seed": int(log["seed"]), "encounter": str(log["encounter"]), "hp": int(log.get("initial_hp", 80))})
        expected_hashes = log.get("snapshot_hashes", [])
        h0 = snapshot_digest(env.raw_state)
        if expected_hashes and h0 != expected_hashes[0]:
            raise AssertionError(f"initial hash mismatch: {h0} != {expected_hashes[0]}")
        if verbose:
            _print_step(0, None, env.raw_state)

        terminated = False
        truncated = False
        for step_i, act in enumerate(log["actions"], start=1):
            act_desc = env.raw_state["actions"][act]
            _, _, terminated, truncated, _ = env.step(int(act))
            h = snapshot_digest(env.raw_state)
            if expected_hashes and step_i < len(expected_hashes) and h != expected_hashes[step_i]:
                raise AssertionError(f"step {step_i} hash mismatch: {h} != {expected_hashes[step_i]}")
            if verbose:
                _print_step(step_i, act_desc, env.raw_state)

        final_status = env.raw_state["status"] if terminated else ("truncated" if truncated else env.raw_state["status"])
        assert final_status == log["status"], f"status mismatch: {final_status} != {log['status']}"
        assert int(env.raw_state["player"]["hp"]) == int(log["final_hp"]), "final_hp mismatch"
        return {
            "seed": log["seed"],
            "encounter": log["encounter"],
            "status": final_status,
            "steps": len(log["actions"]),
            "final_hp": int(env.raw_state["player"]["hp"]),
            "verified": True,
        }
    finally:
        env.close()


def _print_step(step_i: int, act_desc: dict[str, Any] | None, state: dict[str, Any]) -> None:
    p = state["player"]
    enemies = [
        f"{e['kind']}(hp={e['hp']}/{e['max_hp']},blk={e['block']},int={[i['kind'] for i in e['intents']]})"
        for e in state["enemies"]
        if e["hp"] > 0
    ]
    hand = [f"{c['kind']}({c['cost']})" for c in state["hand"]]
    print(
        f"step={step_i:3d} r={state['round']} act={act_desc} -> "
        f"status={state['status']} hp={p['hp']}/{p['max_hp']} blk={p['block']} E={state['energy']} "
        f"hand={hand} enemies={enemies}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a logged STS2 combat failure deterministically.")
    ap.add_argument("log_file", type=Path, help="Path to evaluation JSON or episode log JSON")
    ap.add_argument("--index", type=int, default=0, help="Failure index inside sample_failures")
    ap.add_argument("--verbose", action="store_true", help="Print every step")
    args = ap.parse_args()

    raw = json.loads(args.log_file.read_text(encoding="utf-8"))
    log = raw["sample_failures"][args.index] if "sample_failures" in raw else raw
    result = replay_log(log, verbose=args.verbose)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
