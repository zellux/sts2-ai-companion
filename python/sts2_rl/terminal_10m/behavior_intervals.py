"""Cluster paired interventions by map, retaining repeated continuations together."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(v):
    a = np.asarray(v, dtype=float)
    indices = np.random.default_rng(917).integers(0, len(a), (10000, len(a)))
    return [
        round(100 * float(x), 2)
        for x in (a.mean(), *np.percentile(a[indices].mean(axis=1), [2.5, 97.5]))
    ]


def crossover(path):
    old, new = path.stem.split("-")
    rows = defaultdict(dict)
    for line in path.read_text().splitlines():
        origin, k, res = json.loads(line)
        rows[origin][k] = {label: np.mean(v) for label, v in res.items()}
    print(path.name)
    for origin, entries in rows.items():
        print(
            origin,
            len(entries),
            {
                s: round(100 * np.mean([r[s] for r in entries.values()]), 2)
                for s in next(iter(entries.values()))
            },
        )
        print("combat", interval([r[new] - r[old] for r in entries.values()]))
        if "noPotions" in next(iter(entries.values())):
            print(
                "active potions",
                interval([r[new] - r["noPotions"] for r in entries.values()]),
            )
    shared = sorted(set(rows[old]) & set(rows[new]))
    print("both reach", len(shared))
    for policy in rows[old][shared[0]]:
        print(
            "entry difference",
            policy,
            interval([rows[new][k][policy] - rows[old][k][policy] for k in shared]),
        )
    if "noPotions" in rows[new][shared[0]]:
        print(
            "difference in potion effects",
            interval(
                [
                    (rows[new][k][new] - rows[new][k]["noPotions"])
                    - (rows[old][k][new] - rows[old][k]["noPotions"])
                    for k in shared
                ]
            ),
        )


def branches(path):
    by = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        r, item, key, rep, res = json.loads(line)
        by[item][key].append(res)
    for item, cases in by.items():
        data = np.array(list(cases.values())).mean(axis=1)
        print(item, len(cases), data.mean(0).round(3).tolist())
        for j in range(2):
            print("win" if j else "reach", interval(data[:, 1, j] - data[:, 0, j]))


def confirm(root):
    branches(root / "branches.txt")
    policy = json.loads((root / "shift.json").read_text())
    data = defaultdict(list)
    for line in (root / "branches.txt").read_text().splitlines():
        _, _, k, _, v = json.loads(line)
        data[k].append(v[1][1] - v[0][1])
    assert policy.keys() == data.keys() and all(len(v) == 2 for v in data.values())
    print("menu conditional means", np.mean(list(policy.values()), axis=0))
    print("preference shift", interval([b - a for a, b in policy.values()]))
    print(
        "menu-weighted difference",
        interval([(b - a) * np.mean(data[k]) for k, (a, b) in policy.items()]),
    )


if __name__ == "__main__":
    root = Path("target/behavior_f2")
    for p in sorted(root.glob("*.cross")):
        crossover(p)
    if (root / "branches.txt").exists():
        branches(root / "branches.txt")

    if Path("target/behavior_holdout/shift.json").exists():
        confirm(Path("target/behavior_holdout"))
