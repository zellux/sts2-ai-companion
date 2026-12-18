"""Paired simulator smoke test for the live decision layer, excluding UI plumbing."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
from time import perf_counter

from combat import Combat
from coach_decision import DecisionLayer
from sts2_rl.terminal_10m.env import legal_actions


def play(env, layer, seed, search):
    state = env.run_reset(seed)
    changed = Counter()
    times = []
    projected = comparisons = 0
    for step in range(2500):
        if state["phase"] in ("victory", "game_over"):
            break
        actions = legal_actions(state)
        if not actions:
            raise RuntimeError(f"Missing actions at {seed} step {step} in {state['phase']}")
        index = 0
        if len(actions) > 1:
            start = perf_counter()
            if search:
                with redirect_stdout(StringIO()):
                    d = layer.search(state, list(range(len(actions))))
                index = d.ranking[0][0]
                if index != d.prior:
                    changed[state["phase"]] += 1
                if d.depth:
                    projected += d.branches
                else:
                    comparisons += d.branches
            else:
                (probs, _), = layer.model.evaluate([state])
                index = probs.index(max(probs))
            times.append((perf_counter() - start) * 1000)
        state = env.run_step(index)
    else:
        raise RuntimeError(f"Step limit reached for {seed}")
    return dict(seed=seed, search=search, result=state["phase"], floor=state["total_floor"],
                steps=step, decisions=len(times), changed=changed, projected=projected,
                comparisons=comparisons, p95_ms=round(sorted(times)[int(.95 * len(times))], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("seeds must be positive")
    with redirect_stdout(sys.stderr):
        layer = DecisionLayer()
    with Combat() as env:
        for i in range(args.seeds):
            for search in (False, True):
                row = play(env, layer, f"F5COACH{i}", search)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
