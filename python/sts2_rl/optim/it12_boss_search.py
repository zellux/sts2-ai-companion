"""Generate Act 3 action targets from paired, determinized F5 combat rollouts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random

import torch

from combat import Combat
from ..terminal_10m import checkpoint
from ..terminal_10m.env import TrainingSeeds, legal_actions
from ..terminal_10m.evaluate_boss import BossEntry, RestoreBossEnv, sha256
from ..terminal_10m.model import RunTransformer
from ..terminal_10m.observation import RunEncoder, collate


def load_entries(path, weights):
    data = json.loads(path.read_text())
    meta = data["summary"]
    if meta["checkpoint_sha256"] != sha256(weights):
        raise ValueError("entry checkpoint mismatch")
    split = TrainingSeeds()
    allowed = {split.at(meta["start"] + i) for i in range(meta["runs"])}
    if not data["entries"] or not data["entries"].keys() <= allowed:
        raise ValueError("expected training entries from collect_boss")
    return {k: BossEntry(tuple(v["prefix"]), v["state"]) for k, v in data["entries"].items()}


def paired_wins(statuses, worlds):
    if len(statuses) != 2 * worlds:
        raise ValueError("wrong branch count")
    if any(s not in ("won", "lost") for s in statuses):
        return None
    return [statuses[i::2].count("won") for i in range(2)]


@torch.inference_mode()
def predict(states, model, encoder, device):
    result = []
    for start in range(0, len(states), 128):
        batch = collate([encoder.encode(s) for s in states[start:start + 128]], device)
        probs = model(batch)[0].probs.tolist()
        for s, p in zip(states[start:], probs):
            result.append(p[:len(legal_actions(s))])
    return result


def search(roots, worlds, model, encoder, device):
    # The bridge emits world-major pairs. The outer run state stays fixed in combat.
    groups = []
    for engine, state, candidates, base in roots:
        snaps = engine.search_init(candidates, worlds=worlds, seed_base=base,
                                   source="run", perfect=False)
        groups.append(snaps)
    for _ in range(120):
        pending, states = [], []
        for i, snaps in enumerate(groups):
            for j, snap in enumerate(snaps):
                if snap and snap["status"] in ("play", "decision") and snap["actions"]:
                    pending.append((i, j))
                    states.append(dict(roots[i][1], combat=snap))
        if not pending:
            break
        commands = {}
        for (i, j), p in zip(pending, predict(states, model, encoder, device), strict=True):
            commands.setdefault(i, [None] * (2 * worlds))[j] = p.index(max(p))
        for i, actions in commands.items():
            updated = roots[i][0].search_step(actions)
            for j, action in enumerate(actions):
                if action is not None:
                    groups[i][j] = updated[j]
    return [paired_wins([s and s["status"] for s in snaps], worlds) for snaps in groups]


def play(engines, entries, model, encoder, device, worlds, budget, rng, stride=1, skip=0):
    envs = {k: RestoreBossEnv(e, 2500, entries) for k, e in zip(entries, engines)}
    active = {k: env.reset(k).state for k, env in envs.items()}
    rows, outcomes = [], {}
    counts = dict.fromkeys(active, 0)
    step = 0
    while active:
        roots, keys, actions = [], [], {}
        predictions = predict(list(active.values()), model, encoder, device)
        for (k, state), p in zip(active.items(), predictions, strict=True):
            top = sorted(range(len(p)), key=p.__getitem__, reverse=True)[:2]
            actions[k] = top[0]
            if (state["phase"] == "combat" and len(top) == 2 and counts[k] < budget
                    and step >= skip and (step - skip) % stride == 0):
                roots.append((envs[k].engine, state, top, rng.getrandbits(60)))
                keys.append(k)
                counts[k] += 1
        step += 1
        scores = search(roots, worlds, model, encoder, device)
        for k, (_, state, top, base), wins in zip(keys, roots, scores, strict=True):
            if wins and wins[1] > wins[0]:
                actions[k] = top[1]
            rows.append(dict(seed=k, state=state, candidates=top, base=base, wins=wins,
                             choice=actions[k]))
        for k, action in actions.items():
            t = envs[k].step(action)
            if t.done:
                if t.truncation:
                    raise RuntimeError(f"{k}: {t.truncation}")
                outcomes[k] = t.state["phase"] == "victory"
                del active[k]
            else:
                active[k] = t.state
    return rows, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("entries", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worlds", type=int, default=4, choices=range(1, 33))
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--skip", type=int, default=0)
    args = parser.parse_args()
    if args.budget < 1 or args.stride < 1 or args.skip < 0:
        parser.error("positive budget and stride, nonnegative skip required")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    encoder = RunEncoder()
    model = RunTransformer(encoder)
    checkpoint.load_weights(args.weights, model)
    model.eval().to(device)
    entries = load_entries(args.entries, args.weights)
    report = dict(checkpoint=sha256(args.weights), worlds=args.worlds, budget=args.budget,
                  stride=args.stride, skip=args.skip, rows=[], baseline={}, teacher={})
    rng = random.Random(42)
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(min(16, len(entries)))]
        for start in range(0, len(entries), len(engines)):
            batch = dict(list(entries.items())[start:start + len(engines)])
            for name, budget in (("baseline", 0), ("teacher", args.budget)):
                rows, outcomes = play(engines, batch, model, encoder, device, args.worlds, budget, rng,
                                      args.stride, args.skip)
                report[name].update(outcomes)
                report["rows"].extend(rows)
                print(name, len(batch), sum(outcomes.values()), len(rows), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(report, handle)


if __name__ == "__main__":
    main()
