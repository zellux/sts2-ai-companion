"""Compare greedy and policy-guided search on fixed single-turn combat trees."""
import argparse
import heapq
import json
from math import log
from pathlib import Path
from time import perf_counter

import torch

from .mechanics_benchmark import snapshot
from .observation import collate
from .tactical import PAIRS, append, enemy_phase, fixtures, grade, panel

BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024)


def score(c):
    if c["status"] == "lost" or c["player"]["hp"] <= 0:
        return (-1,)
    incoming = {e["id"]: e["intents"][0]["attack"] for e in c["enemies"]}
    safe, clear = enemy_phase(c["player"], c["enemies"], incoming)
    return (int(c["status"] == "won"), clear, safe, -sum(e["hp"] for e in c["enemies"]))


def search(root, policy):
    """Enumerate lines by summed log gap to local argmax. First line is greedy."""
    queue = [(0., (), (), root, False)]
    calls = 0
    while queue:
        cost, indices, path, node, end = heapq.heappop(queue)
        state = node["state"]
        c = state["combat"]
        if end or c["status"] in ("won", "lost"):
            yield score(c), path, calls
            if c["status"] == "won":
                return
            continue
        probs = policy(state)
        calls += 1
        best = max(probs)
        for i, (label, p) in enumerate(zip(node["labels"], probs, strict=True)):
            child = node["next"][str(i)]
            route = path if label == "END" else append(path, label)
            gap = log(best) - log(max(p, 1e-45))
            heapq.heappush(queue, (cost + gap, indices + (i,), route, child or node, child is None))


@torch.inference_mode()
def evaluate(model, encoder, nodes):
    def policy(state):
        obs = collate([encoder.encode(state)], torch.device("cpu"))
        return model(obs)[0].probs[0].tolist()

    policy(next(iter(nodes.values()))["state"])
    rows = {b: {} for b in BUDGETS}
    for case in fixtures():
        if "prefix" in case or case["goal"] == "unavoidable_loss":
            continue
        key = case["id"]
        lines = search(nodes[key], policy)
        incumbent = None
        n = 0
        start = perf_counter()
        for budget in BUDGETS:
            while n < budget:
                line = next(lines, None)
                if line is None:
                    break
                value, path, calls = line
                n += 1
                if incumbent is None or value > incumbent:
                    incumbent, chosen = value, path
            rows[budget][key] = dict(plays=chosen, calls=calls, lines=n,
                                     ms=round(1000 * (perf_counter() - start), 3))
    results = {}
    for budget, batch in rows.items():
        passed = {c["id"] for c in fixtures() if c["id"] in batch
                  and grade(c, batch[c["id"]]["plays"])["miss"] is None}
        results[budget] = dict(complete=len(passed), pairs=sum(a in passed and b in passed for a, b in PAIRS),
                               passed=sorted(passed), calls=sum(r["calls"] for r in batch.values()),
                               ms=round(sum(r["ms"] for r in batch.values()), 2), rows=batch)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("checkpoints", nargs="+", metavar="LABEL=PATH")
    args = parser.parse_args()
    nodes = panel(full_tree=True)
    stages = {}
    for spec in args.checkpoints:
        label, path = spec.split("=", 1)
        stages[label] = snapshot(Path(path), nodes, evaluator=evaluate)
        print(label, [v["complete"] for v in stages[label]["results"].values()], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stages, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
