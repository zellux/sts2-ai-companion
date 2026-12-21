"""Record one bounded SpireCoach session with greedy F6 or F7. Observe only by default."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import time

import torch

from coach_f5 import LiveAdapter
from sts2_rl.terminal_10m.checkpoint import migrate_inputs
from sts2_rl.terminal_10m.input_guard import InputGuard
from coach_series import Series, TIMELINE, series_frame
from live_coach import ADDRESS, AutoCombat, StableDecision, receive
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--wins", type=int, help="Play successive single-player runs to this many victories")
    budget.add_argument("--send", type=int, default=0, help="Maximum commands, including menu moves")
    parser.add_argument("--stop-before-combat", action="store_true")
    args = parser.parse_args()
    if args.wins is not None and (args.wins < 1 or args.stop_before_combat):
        parser.error("--wins requires a positive goal and continuous play")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    series = Series(args.output.with_suffix(".progress.json"), args.wins, digest) if args.wins else None
    if series and (series.complete or series.stop_file.exists()):
        return
    torch.set_num_threads(3)
    data = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    arm, version = data["settings"]["arm"], data.get("input_version", 1)
    if data["format_version"] != 1 or arm not in ("F6", "F7") or version not in (1, 2, 3):
        raise ValueError("Expected F6 or F7")
    if data["settings"].get("input_version", version) != version or (version == 3 and arm != "F7"):
        raise ValueError("Checkpoint input metadata disagree")
    guard = InputGuard(args.output.with_suffix(".input-errors"), live=True)
    encoder = RunEncoder(f6=True, inputs_v2=True, event_offers=version == 3, guard=guard)
    legacy = data["model"]["embeddings.card.weight"].shape[0] == encoder.inputs.cards
    if (version == 1) != legacy or (arm == "F7" and legacy):
        raise ValueError("Checkpoint vocabulary and input version disagree")
    model = RunTransformer(encoder, num_value_heads=5).eval()
    migrate_inputs(model, data["model"])
    model.load_state_dict(data["model"])
    adapter, stable, auto = LiveAdapter(event_offers=version == 3), StableDecision(), AutoCombat()
    previous = current = choice = None
    stamp = sent = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, args.output.open("a" if series else "x") as out:
        sock.bind(ADDRESS)
        sock.setblocking(False)

        def record(**fields):
            print(json.dumps(dict(time=stamp, **fields), ensure_ascii=False), file=out, flush=True)

        record(update=data["updates"], sha256=digest, target_wins=args.wins, arm=arm, input_version=encoder.inputs.version)
        deadline = time.monotonic() + 15
        while series or time.monotonic() < deadline:
            if series and series.stop_file.exists():
                series.save("stopped", stamp, current or {})
                return
            time.sleep(.03)
            frame, stamp = receive(sock, stamp)
            if series:
                frame = series_frame(frame)
            if not series and sent and time.time() * 1000 - stamp >= 12000:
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
                if series:
                    if status not in ("play", "run") or not live.get("token"):
                        series.save("waiting", stamp, live)
                        continue
                    if series.accept(live, stamp):
                        adapter, previous, auto = LiveAdapter(event_offers=version == 3), None, AutoCombat()
                    if series.complete:
                        record(complete=series.wins)
                        return
                elif status not in ("play", "run") or (sent and not auto.matches(live)):
                    return
                if series and live.get("screen") == "GameOver":
                    record(result=live["won"], wins=series.wins)
                    state, indices = None, [0]
                elif series and live.get("screen") == "StartRun" and live["actions"][0]["type"] in TIMELINE:
                    state, indices = None, [0]
                else:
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
                if (not series and sent >= args.send) or (args.stop_before_combat and status == "play"):
                    return
                if not sent or (series and not auto.matches(live)):
                    auto.arm(live, full=True)
            if auto.step(sock, live, choice, stamp):
                adapter.on_sent(live, choice)
                sent += 1
                record(sent=choice)
                deadline = time.monotonic() + 15
        raise TimeoutError("No progress for 15 seconds")


if __name__ == "__main__":
    main()
