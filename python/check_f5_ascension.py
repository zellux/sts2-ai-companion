"""Paired F5 full runs, with the same seed panel at every ascension."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import torch

from check_coach_search import play
from coach_decision import DecisionLayer
from combat import Combat
from sts2_rl.eval import _paired_ci


def setup():
    global layer
    with redirect_stdout(sys.stderr):
        layer = DecisionLayer()
    torch.set_num_threads(1)


def panel(job):
    seed, search, levels = job
    with Combat() as env:
        return [play(env, layer, seed, search, a) for a in levels]


def wilson(wins, n):
    z = 1.96
    p = wins / n
    center = p + z**2 / (2 * n)
    half = z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return [round((center + sign * half) / (1 + z**2 / n), 5) for sign in (-1, 1)]


def summarize(rows, seeds, search, levels=range(4)):
    """Reject partial panels, duplicate runs and accidental mixes of search modes."""
    by_key = {(r["seed"], r["ascension"]): r for r in rows}
    keys = {(s, a) for s in seeds for a in levels}
    if len(rows) != len(keys) or by_key.keys() != keys:
        raise ValueError("Expected one result per seed and ascension")
    if any(r["search"] != search or r["result"] not in ("victory", "game_over", "step_limit") for r in rows):
        raise ValueError("Unexpected search mode or nonterminal result")
    summary = []
    for a in levels:
        group = [by_key[s, a] for s in seeds]
        won = np.array([r["result"] == "victory" for r in group], dtype=int)
        wins = int(won.sum())
        if a == levels[0]:
            baseline = won
        entry = dict(ascension=a, runs=len(group), wins=wins, win_rate=wins / len(group),
                     wilson95=wilson(wins, len(group)),
                     truncations=sum(r["result"] == "step_limit" for r in group),
                     act1_clears=sum(r["act_index"] >= 1 for r in group),
                     act2_clears=sum(r["act_index"] >= 2 for r in group),
                     mean_ending_floor=round(sum(r["floor"] for r in group) / len(group), 2))
        if a != levels[0]:
            delta = _paired_ci(won - baseline)
            entry[f"delta_vs_a{levels[0]}"] = {k: delta[k] for k in ("mean", "ci95_low", "ci95_high")}
        summary.append(entry)
    fields = ("seed", "ascension", "start_hp", "act_index", "result", "floor", "steps",
              "last_phase", "last_action")
    return dict(search=search, seeds=seeds, summary=summary,
                outcomes=[{k: r[k] for k in fields if k in r} for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--min-ascension", type=int, default=0)
    parser.add_argument("--max-ascension", type=int, default=3)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--summarize", type=Path, help="Read a completed JSONL panel instead of playing")
    args = parser.parse_args()
    if min(args.seeds, args.workers) < 1:
        parser.error("seeds and workers must be positive")
    if not 0 <= args.min_ascension <= args.max_ascension <= 10:
        parser.error("expected 0 <= min-ascension <= max-ascension <= 10")
    levels = range(args.min_ascension, args.max_ascension + 1)
    seeds = [f"F5ASC{i}" for i in range(args.offset, args.offset + args.seeds)]
    if args.summarize:
        rows = [json.loads(line) for line in args.summarize.read_text().splitlines()]
        print(json.dumps(summarize(rows, seeds, args.search, levels)))
        return
    jobs = [(seed, args.search, levels) for seed in seeds]
    with ProcessPoolExecutor(args.workers, initializer=setup) as pool:
        for future in as_completed([pool.submit(panel, job) for job in jobs]):
            for row in future.result():
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
