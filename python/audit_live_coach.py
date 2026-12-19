"""Record one bounded SpireCoach session with greedy F6. Observe only by default."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import time

import torch

from coach_f5 import LiveAdapter
from live_coach import ADDRESS, AutoCombat, StableDecision, receive
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--send", type=int, default=0, help="Maximum commands, including menu moves")
    parser.add_argument("--stop-before-combat", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if data["format_version"] != 1 or data["settings"]["arm"] != "F6":
        raise ValueError("Expected F6")
    encoder = RunEncoder(f6=True)
    model = RunTransformer(encoder, num_value_heads=5).eval()
    model.load_state_dict(data["model"])
    adapter, stable, auto = LiveAdapter(), StableDecision(), AutoCombat()
    previous = current = choice = None
    stamp = sent = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, args.output.open("x") as out:
        sock.bind(ADDRESS)
        sock.setblocking(False)

        def record(**fields):
            print(json.dumps(dict(time=stamp, **fields), ensure_ascii=False), file=out, flush=True)

        record(update=data["updates"], sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            time.sleep(.03)
            frame, stamp = receive(sock, stamp)
            if sent and time.time() * 1000 - stamp >= 12000:
                raise TimeoutError("Lost game connection")
            live = stable.update(frame, stamp)
            if not live:
                continue
            if live != current:
                current = live
                choice = None
                auto.observe(live)
                status = live["status"]
                if status in ("idle", "busy"):
                    continue
                record(snapshot={k: v for k, v in live.items()
                                 if k not in ("token", "peer", "session", "battle")})
                print(status, live.get("screen"), live.get("floor"), live.get("round"), flush=True)
                if status not in ("play", "run") or (sent and not auto.matches(live)):
                    return
                state, indices = adapter.prepare(live)
                probs = None
                if state is not None:
                    if previous is not None and previous[0] == live.get("battle"):
                        encoder.advance(previous[1], state)
                    previous = live.get("battle"), state
                    obs = encoder.encode(state)
                    policy, _ = model(collate([obs], torch.device("cpu")))
                    if not torch.isfinite(policy.probs).all():
                        raise ValueError("Invalid probabilities")
                    probs = policy.probs[0].tolist()
                    record(phase=state["phase"], inputs={
                        k: dict(features=t.features.tolist(), ids=[i.tolist() for i in t.ids])
                        for k, t in obs.items()})
                choice = indices[probs.index(max(probs)) if probs else 0]
                record(indices=indices, probabilities=probs, choice=choice)
                if sent >= args.send or (args.stop_before_combat and status == "play"):
                    return
                if not sent:
                    auto.arm(live, full=True)
            if auto.step(sock, live, choice, stamp):
                adapter.on_sent(live, choice)
                sent += 1
                record(sent=choice)
                deadline = time.monotonic() + 15
        raise TimeoutError("No progress for 15 seconds")


if __name__ == "__main__":
    main()
