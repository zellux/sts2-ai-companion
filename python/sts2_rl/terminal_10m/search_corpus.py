"""Collect paired combat outcomes offline. Never update policy weights."""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random

import torch
from combat import Combat
from . import checkpoint, f7
from .env import FullRunEnv, legal_actions
from .model import RunTransformer
from .observation import RunEncoder, collate

HALF = 8
LIMIT = 10


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obs):
    h = hashlib.sha256()
    for name, group in sorted(obs.items()):
        for a in (group.features, *group.ids):
            h.update(str((name, a.shape, a.dtype)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def split_seed(i):
    split = ("test", "dev")[i % 10] if i % 10 < 2 else "train"
    return split, f"QSC1{split.upper()}{i}"


def choose(outcomes, greedy):
    # Each outcome is [win, surviving HP, potions left]. Select on first half only.
    def totals(rows):
        return tuple(map(sum, zip(*rows, strict=True)))

    def rank(i):
        return (*totals(outcomes[i][:HALF]), i == greedy)

    winner = max(range(len(outcomes)), key=rank)
    if winner == greedy:
        return winner, False
    for start in (0, HALF):
        a, b = (totals(outcomes[i][start:start + HALF]) for i in (winner, greedy))
        if a[0] < b[0] or a[2] < b[2] or (a[0] == b[0] and a[1] - b[1] < 2 * HALF):
            return winner, False
    return winner, True


def branch_state(parent, snap):
    state = dict(parent, combat=snap, relic_display=snap.pop("relic_display"),
                 potions=snap["potions"], potions_held=len(snap["potions"]))
    encoder.advance(parent, state)
    return state


def predict(states):
    global checked
    obs = [encoder.encode(s) for s in states]
    checked += len(obs)
    probs = model(collate(obs, torch.device("cpu")))[0].probs.tolist()
    return [p[:len(legal_actions(s))] for p, s in zip(probs, states, strict=True)]


def rollout(engine, root, base):
    n = len(legal_actions(root))
    snaps = engine.search_init(range(n), worlds=2 * HALF, seed_base=base, source="run", perfect=False)
    parents = [root] * (2 * HALF * n)
    results = [None] * len(parents)
    for _ in range(160):
        active = []
        for j, c in enumerate(snaps):
            if results[j] is not None:
                continue
            if not c:
                raise ValueError("missing candidate")
            if c["status"] in ("won", "lost"):
                win = int(c["status"] == "won")
                results[j] = [win, win * c["player"]["hp"], len(c["potions"])]
            elif c["status"] in ("play", "decision"):
                parents[j] = branch_state(parents[j], c)
                active.append(j)
            else:
                raise ValueError(c.get("unsupported_reason", c["status"]))
        if not active:
            return [results[i::n] for i in range(n)]
        commands = [None] * len(results)
        for start in range(0, len(active), 128):
            ids = active[start:start + 128]
            for j, p in zip(ids, predict([parents[j] for j in ids]), strict=True):
                commands[j] = p.index(max(p))
        snaps = engine.search_step(commands)
    return None


def sample(engine, seed):
    rng = random.Random(seed)
    env = FullRunEnv(engine)
    t = env.reset(seed)
    prefix, fights, counts = [], {}, {}
    while not t.done:
        s = t.state
        p, = predict([s])
        if s["phase"] == "combat" and len(p) > 1:
            floor = s["total_floor"]
            counts[floor] = counts.get(floor, 0) + 1
            if rng.randrange(counts[floor]) == 0:
                engine.run_save(floor)
                fights[floor] = (s, p, len(prefix))
        a = p.index(max(p))
        prefix.append(a)
        t = env.step(a)
        encoder.advance(s, t.state)
    if t.truncation:
        raise ValueError((seed, t.truncation))
    floors = list(fights)
    rng.shuffle(floors)
    floors.sort(key=lambda f: fights[f][0]["combat"]["room"] == "Monster")
    return prefix, [(f, *fights[f]) for f in floors[:LIMIT]]


def init(engine, out, weights, sha):
    global model, encoder, directory
    torch.set_num_threads(1)
    directory = out
    encoder = RunEncoder(f6=True, inputs_v2=True, guard=f7.configure(engine, out))
    if digest(weights.read_bytes()) != sha:
        raise ValueError("weights changed")
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    params = payload["model"]
    if (payload["format_version"] != 1 or payload["settings"]["arm"] != "F6"
            or payload.get("input_version", 1) != 1
            or params["embeddings.card.weight"].shape[0] != encoder.inputs.cards):
        raise ValueError("expected frozen legacy F6 weights")
    model = RunTransformer(encoder, num_value_heads=5).eval()
    checkpoint.migrate_inputs(model, params)
    model.load_state_dict(params, strict=True)


@torch.inference_mode()
def collect(i):
    global checked
    checked = 0
    split, seed = split_seed(i)
    path = directory / split / (seed + ".json.gz")
    rows = []
    with Combat() as engine:
        prefix, roots = sample(engine, seed)
        for floor, state, p, step in roots:
            restored = engine.run_load(floor)
            if restored != {k: v for k, v in state.items() if k != "_card_instances"}:
                raise ValueError("restore mismatch")
            base = int(digest(f"{seed}/{step}".encode())[:15], 16)
            outcomes = rollout(engine, state, base)
            if outcomes is None:
                continue
            greedy = p.index(max(p))
            teacher, keep = choose(outcomes, greedy)
            rows.append(dict(step=step, state=state, fingerprint=fingerprint(encoder.encode(state)),
                             probs=p, greedy=greedy, candidate=teacher, confirmed=keep,
                             world_seed=base, outcomes=outcomes))
    summary = dict(seed=seed, split=split, checked=checked, errors=0, roots=len(rows),
                   timed_out=len(roots)-len(rows), confirmed=sum(r["confirmed"] for r in rows))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(dict(summary=summary, actions=prefix, rows=rows), f, separators=(",", ":"))
    tmp.replace(path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    engine, protocol = f7.preflight()
    sha = digest(args.weights.read_bytes())
    config = dict(version=1, weights=sha, protocol=protocol, engine=digest(Path(engine).read_bytes()),
                  collector=digest(Path(__file__).read_bytes()), worlds=2*HALF, limit=LIMIT)
    for split in ("train", "dev", "test"):
        (args.out / split).mkdir(parents=True, exist_ok=True)
    meta = args.out / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("incompatible collection")
    meta.write_text(json.dumps(config, indent=2))
    pending = [i for i in range(args.runs) for split, seed in [split_seed(i)]
               if not (args.out / split / (seed + ".json.gz")).exists()]
    setup = engine, args.out, args.weights, sha
    init(*setup)
    with mp.get_context("spawn").Pool(args.workers, initializer=init, initargs=setup) as pool:
        for result in pool.imap_unordered(collect, pending, chunksize=1):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
