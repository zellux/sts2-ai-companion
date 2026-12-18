"""Cross frozen policies on verified Act 3 Boss entries from behavior_collect."""

from contextlib import ExitStack
import argparse
import json
import random
from pathlib import Path

import torch
from combat import Combat
from .behavior_collect import ROOT, STAGES
from . import checkpoint
from .env import legal_actions
from .model import RunTransformer
from .observation import RunEncoder, collate


def recover(engine, key, log):
    entry = next(z for z in log if z[0] == "boss")
    s = engine.run_reset(key)
    for j in log[0][1][: entry[-1]]:
        # Intermediate observations are unused. Check errors, then decode the last.
        engine.process.stdin.write(b'{"op":"run_step","index":%d}\n' % j)
        engine.process.stdin.flush()
        line = engine.process.stdout.readline()
        if not line or b'"error":' in line:
            raise ValueError((key, line[:100]))
    s = json.loads(line)
    assert s["act_index"] == 2 and s["combat"]["room"] == "Boss"
    assert entry[1:-1] == [
        s["boss_id"],
        s["hp"],
        s["max_hp"],
        [x["id"] for x in s["deck"]],
        [x["id"] for x in s["relics"]],
    ]
    engine.run_save()
    assert engine.run_load() == s
    return s


@torch.inference_mode()
def fight(engines, keys, model, enc, rep, block=False):
    states = {i: e.run_load() for i, e in enumerate(engines)}
    rng = [random.Random(f"{k}-{rep}") for k in keys]
    wins = [0] * len(keys)
    for step in range(2500):
        if not states:
            return wins
        ids = list(states)
        obs = collate([enc.encode(states[i]) for i in ids], torch.device("cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = model(obs)[0].probs.tolist()
        for i, p in zip(ids, probs, strict=True):
            size = len(legal_actions(states[i]))
            weights = p[:size]
            if block:
                masked = [
                    0 if a["type"] == "potion" else v
                    for a, v in zip(legal_actions(states[i]), weights, strict=True)
                ]
                if sum(masked):
                    weights = masked
            j = rng[i].choices(range(size), weights=weights)[0]
            s = engines[i].run_step(j)
            if s["phase"] in ("victory", "game_over"):
                wins[i] = int(s["phase"] == "victory")
                del states[i]
            else:
                states[i] = s
    raise RuntimeError("unfinished continuation")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stages", nargs=2, default=["R960", "R980"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--block",
        action="store_true",
        help="Also mask active potion use for the later model",
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    enc = RunEncoder()
    models = {}
    for label in args.stages:
        model = RunTransformer(enc, num_value_heads=5, value_logits=True)
        checkpoint.load_weights(
            Path(f"target/terminal_10m_f5/tier-{STAGES[label][1]:03}.pt"), model
        )
        models[label] = model.eval().cuda()
    logs = {}
    for f in args.root.glob("*.jsonl"):
        with f.open() as inp:
            for line in inp:
                if not line.endswith("\n"):
                    continue
                (s, k), _, _, log = json.loads(line)
                if s in models and any(e[0] == "boss" for e in log):
                    logs[s, k] = [log[0], next(z for z in log if z[0] == "boss")]
    output = args.root / ("-".join(args.stages) + ".cross")
    with ExitStack() as stack, output.open("w") as out:
        all_engines = [stack.enter_context(Combat()) for _ in range(96)]
        ids = sorted(logs)
        for start in range(0, len(ids), 96):
            batch = ids[start : start + 96]
            engines = all_engines[: len(batch)]
            for e, (label, key) in zip(engines, batch, strict=True):
                recover(e, key, logs[label, key])
            result = [{} for _ in batch]
            arms = list(models.items())
            if args.block:
                arms.append(("noPotions", models[args.stages[-1]]))
            for label, model in arms:
                for rep in range(args.reps):
                    wins = fight(
                        engines,
                        [k for _, k in batch],
                        model,
                        enc,
                        rep,
                        label == "noPotions",
                    )
                    for row, w in zip(result, wins, strict=True):
                        row.setdefault(label, []).append(w)
            for i, row in zip(batch, result, strict=True):
                print(json.dumps([*i, row]), file=out)
            out.flush()
            print(start + len(batch), len(ids), flush=True)


if __name__ == "__main__":
    main()
