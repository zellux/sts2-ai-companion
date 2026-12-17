"""Paired full-run greedy F5 evaluation with shared prefixes before the final Boss."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from combat import Combat
from ..terminal_10m import checkpoint
from ..terminal_10m.curriculum import CurriculumEnv, VICTORY
from ..terminal_10m.env import legal_actions
from ..terminal_10m.evaluate_boss import is_act3_boss, sha256
from ..terminal_10m.model import RunTransformer
from ..terminal_10m.observation import RunEncoder
from .it12_boss_search import predict, search


def advance(envs, model, encoder, device, *, prefix=False, worlds=0):
    active = dict(envs)
    logs = {k: [] for k in active}
    rng = {k: random.Random("it12/" + k) for k in active}
    step = 0
    while active:
        states = {k: e.current.state for k, e in active.items()}
        choices = {k: 0 for k in states}
        keys = [k for k, s in states.items() if len(legal_actions(s)) > 1]
        probs = predict([states[k] for k in keys], model, encoder, device)
        roots = {}
        for k, p in zip(keys, probs, strict=True):
            top = sorted(range(len(p)), key=p.__getitem__, reverse=True)[:2]
            choices[k] = top[0]
            if worlds and step % 8 == 4 and len(logs[k]) < 6 and is_act3_boss(states[k]):
                roots[k] = (active[k].engine, states[k], top, rng[k].getrandbits(60))
        if roots:
            scores = search(list(roots.values()), worlds, model, encoder, device)
            for k, wins in zip(roots, scores, strict=True):
                _, _, top, base = roots[k]
                if wins and wins[1] > wins[0]:
                    choices[k] = top[1]
                logs[k].append(dict(step=step, top=top, base=base, wins=wins, action=choices[k]))
        for k, choice in choices.items():
            t = active[k].step(choice)
            if t.done or (prefix and is_act3_boss(t.state)):
                del active[k]
        step += 1
    return logs


def outcome(env):
    if not env.current.done:
        raise ValueError("unfinished run")
    return dict(cleared=env.progress.cleared, truncation=env.current.truncation,
                victory=env.current.state["phase"] == "victory")


def paired(envs, model, encoder, device, worlds):
    start = perf_counter()
    advance(envs, model, encoder, device, prefix=True)
    prefix_s = perf_counter() - start
    rows, finals = {}, {}
    for k, e in envs.items():
        rows[k] = dict(seed=k, arrivals=e.progress.arrivals.copy(), passes=e.progress.passes.copy(),
                       search_log=[])
        if e.current.done:
            rows[k]["baseline"] = rows[k]["search"] = outcome(e)
        else:
            e.engine.run_save()
            rows[k]["boss"] = e.current.state["boss_id"]
            finals[k] = e
    print("prefix", len(envs), "arrivals", len(finals), "seconds", round(prefix_s, 1), flush=True)
    times = dict(prefix=prefix_s)
    for arm in ("baseline", "search"):
        start = perf_counter()
        for offset in range(0, len(finals), 20):
            batch = dict(list(finals.items())[offset:offset + 20])
            restored = {}
            for k, e in batch.items():
                restored[k] = CurriculumEnv(e.engine, e.max_steps, VICTORY, {})
                r = restored[k]
                r.steps, r.progress, r.current, r.target = e.steps, deepcopy(e.progress), e.current, VICTORY
                if e.engine.run_load() != r.current.state:
                    raise RuntimeError(f"snapshot mismatch for {k}")
            logs = advance(restored, model, encoder, device, worlds=worlds if arm == "search" else 0)
            for k, r in restored.items():
                rows[k][arm] = outcome(r)
                if arm == "search":
                    rows[k]["search_log"] = logs[k]
        times[arm] = perf_counter() - start
        print(arm, sum(r[arm]["victory"] for r in rows.values()), round(times[arm], 1), flush=True)
    return list(rows.values()), times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=4, choices=range(1, 33))
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.out.exists():
        parser.error("use nonnegative start, positive count and a fresh output path")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    encoder = RunEncoder()
    model = RunTransformer(encoder)
    checkpoint.load_weights(args.weights, model)
    model.eval().to(device)
    report = dict(weights=args.weights.name, sha256=sha256(args.weights), worlds=args.worlds,
                  device=torch.cuda.get_device_name(), batches=[], games=[])
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(min(100, args.count))]
        for start in range(0, args.count, len(engines)):
            envs = {}
            for i, engine in enumerate(engines[:args.count - start]):
                seed = f"IT12PAIR{args.start + start + i}"
                envs[seed] = CurriculumEnv(engine, 2500, VICTORY, {})
                envs[seed].reset(seed)
            games, times = paired(envs, model, encoder, device, args.worlds)
            report["games"].extend(games)
            report["batches"].append(times)
            args.out.write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
