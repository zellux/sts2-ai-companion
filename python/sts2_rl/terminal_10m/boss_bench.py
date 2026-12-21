"""Fixed-entry Act 3 combat benchmark. CPU inference, no optimizer or training seeds."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random

import torch

from combat import Combat
from .env import legal_actions
from .f7 import configure, preflight
from .model import RunTransformer
from .observation import RunEncoder, collate


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def policy(label, guard, digest):
    arm, number = label.split("-")
    path = Path(f"target/terminal_10m_{arm.lower()}/tier-{int(number):03}.pt")
    data = torch.load(path, map_location="cpu", weights_only=True)
    cfg = data["settings"]
    version = 3 if arm == "F7" else 1
    if (data["format_version"] != 1 or data["updates"] != int(number)
            or cfg["arm"] != arm or data.get("input_version", 1) != version
            or cfg.get("input_version", 1) != version
            or (version == 3 and cfg["vocabulary_sha256"] != digest)):
        raise ValueError(f"Incompatible checkpoint {label}")
    enc = RunEncoder(f6=arm != "F5", inputs_v2=version == 3, event_offers=version == 3, guard=guard)
    model = RunTransformer(enc, num_value_heads=5, value_logits=True)
    model.load_state_dict(data["model"], strict=True)
    return enc, model.eval(), sha(path)


def opening(s):
    return (s["phase"] == "combat" and s["act_index"] == 2 and s["combat"]["room"] == "Boss")


def fingerprint(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def play(engines, rows, agent, rep=None):
    enc, model, _ = agent
    prefix = rep is None
    states, draws, results = {}, {}, {}
    for i, row in enumerate(rows):
        if prefix:
            states[i] = engines[i].run_reset(row["seed"])
        else:
            states[i] = engines[i].run_load()
            if fingerprint(states[i]) != row["entry"]:
                raise ValueError(f"Entry mismatch {row['seed']}")
            draws[i] = random.Random(f"{row['seed']}-{rep}")
    checked = 0
    for _ in range(2500):
        if not states:
            return results, checked
        ids = list(states)
        obs = collate([enc.encode(states[i]) for i in ids], torch.device("cpu"))
        checked += len(ids)
        probs = model(obs)[0].probs.tolist()
        for i, p in zip(ids, probs, strict=True):
            state = states[i]
            n = len(legal_actions(state))
            action = (draws[i].choices(range(n), weights=p[:n])[0] if rep
                      else max(range(n), key=p.__getitem__))
            s = engines[i].run_step(action)
            if prefix:
                rows[i]["actions"].append(action)
            if prefix and opening(s):
                rows[i].update(entry=fingerprint(s), boss=s["boss_id"], hp=s["hp"],
                               max_hp=s["max_hp"], potions=s["potions_held"])
                del states[i]
            elif s["phase"] in ("game_over", "victory"):
                if prefix and s["phase"] == "victory":
                    raise RuntimeError("missed Boss opening")
                results[i] = int(s["phase"] == "victory")
                del states[i]
            else:
                enc.advance(state, s)
                states[i] = s
    raise RuntimeError("unfinished run")


def evaluate(args, engines, entries, path, guard, digest):
    for e, row in zip(engines, entries):
        e.run_reset(row["seed"])
        for action in row["actions"]:
            state = e.run_step(action)
        if not opening(state) or fingerprint(state) != row["entry"]:
            raise ValueError(f"Replay mismatch {row['seed']}")
        e.run_save()
    for label in args.stages:
        agent = policy(label, guard, digest)
        dest = path.with_suffix(f".{label}.json")
        record = dict(panel=sha(path), checkpoint=agent[2], wins=[], checked=[])
        if dest.exists():
            saved = json.loads(dest.read_text())
            if any(saved[k] != record[k] for k in ("panel", "checkpoint")):
                raise ValueError("stale results")
            record = saved
        for rep in range(len(record["wins"]), args.samples + 1):
            results, checked = play(engines, entries, agent, rep)
            wins = [results[i] for i in range(len(entries))]
            record["wins"].append(wins)
            record["checked"].append(checked)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(dest)
            print(label, rep, sum(wins), checked, "errors=0", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("target/boss_bench"))
    ap.add_argument("--source", default="F7-340")
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--stages", nargs="+")
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()
    if min(args.count, args.batch, args.threads) < 1 or min(args.offset, args.samples) < 0:
        ap.error("invalid batch, thread, start or sampling parameters")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    engine, digest = preflight()
    guard = configure(engine, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    source = policy(args.source, guard, digest)
    meta = dict(source=args.source, source_sha=source[2], engine=sha(Path(engine)), vocabulary=digest,
                batch=args.batch, torch=str(torch.__version__), threads=args.threads)
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(args.batch)]
        for start in range(args.offset, args.offset + args.count, args.batch):
            count = min(args.batch, args.offset + args.count - start)
            path = args.out / f"{args.source}-{start}-{count}.json"
            if path.exists():
                panel = json.loads(path.read_text())
                if panel["meta"] != meta:
                    raise ValueError("panel configuration changed")
            else:
                rows = [dict(seed=f"BOSSTESTV1{i}", actions=[]) for i in range(start, start + count)]
                _, checked = play(engines, rows, source)
                panel = dict(meta=meta, checked=checked, rows=rows)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(panel))
                tmp.replace(path)
            entries = [r for r in panel["rows"] if "entry" in r]
            print(start, len(entries), panel["checked"], "errors=0", flush=True)
            if args.stages:
                evaluate(args, engines, entries, path, guard, digest)


if __name__ == "__main__":
    main()
