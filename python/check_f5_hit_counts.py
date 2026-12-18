"""Pair greedy F5 with an action-preview-only hit-count intervention."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import sys

import torch

from coach_f5 import F5
from combat import Combat
from sts2_rl.terminal_10m.env import legal_actions


def setup():
    global model
    with redirect_stdout(sys.stderr):
        model = F5()
    torch.set_num_threads(1)


def adjusted(state):
    combat = state["combat"]
    powers = {e["id"]: dict(e["powers"]) for e in combat["enemies"]}
    actions = []
    kinds = set()
    for action in combat["actions"]:
        if action["type"] == "play":
            kind = combat["hand"][action["slot"]]["kind"]
            if kind in ("TwinStrike", "Thrash"):
                hits = 2
            elif kind == "FiendFire":
                hits = len(combat["hand"]) - 1
            elif kind == "Dismantle" and powers[action["target"]].get("Vulnerable", 0) > 0:
                hits = 2
            else:
                hits = None
            if hits is not None and hits != action["preview"]["repeat"]:
                preview = dict(action["preview"], repeat=max(1, hits))
                if hits == 0:
                    preview["damage"] = 0
                action = dict(action, preview=preview)
                kinds.add(kind)
        actions.append(action)
    return dict(state, combat=dict(combat, actions=actions)), sorted(kinds)


def top(state):
    (probs, _), = model.evaluate([state])
    return probs.index(max(probs))


def run(job):
    seed, intervene = job
    counts = Counter()
    changes = []
    with Combat() as env:
        state = env.run_reset(seed)
        for step in range(2500):
            if state["phase"] in ("game_over", "victory"):
                break
            actions = legal_actions(state)
            idx = top(state) if len(actions) > 1 else 0
            if state["phase"] == "combat" and len(actions) > 1:
                counts["combat_choices"] += 1
                shadow, kinds = adjusted(state)
                if kinds:
                    counts["rescored"] += 1
                    counts.update(kinds)
                    alt = top(shadow)
                    if idx != alt:
                        def describe(i):
                            a = actions[i]
                            name = state["combat"]["hand"][a["slot"]]["kind"] if a["type"] == "play" else a["type"]
                            return [i, name, a.get("target")]
                        changes.append(dict(step=step, floor=state["total_floor"], edited=kinds,
                                            original=describe(idx), shadow=describe(alt)))
                        if intervene:
                            idx = alt
            state = env.run_step(idx)
    return dict(seed=seed, intervene=intervene, end=state["phase"], floor=state["total_floor"],
                counts=counts, changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    args = parser.parse_args()
    jobs = [(f"F5ASC{i}", intervene) for i in range(args.seeds) for intervene in (False, True)]
    with ProcessPoolExecutor(8, initializer=setup) as pool:
        print(json.dumps(list(pool.map(run, jobs)), indent=2))
