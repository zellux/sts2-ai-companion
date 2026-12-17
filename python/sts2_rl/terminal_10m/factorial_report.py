"""Summarize four-arm run outcomes with paired seed-block percentile intervals."""
import argparse
import json
from pathlib import Path

import numpy as np

from .factorial import ARMS


def summarize(data):
    games = data["games"]
    if not games or not all(set(row) == set(ARMS) for row in games.values()):
        raise ValueError("expected complete four-arm seed blocks")
    dropped = [seed for seed, row in games.items() if any(g["truncation"] for g in row.values())]
    seeds = [seed for seed in games if seed not in dropped]
    if not seeds:
        raise ValueError("no complete runs")
    rows = [[games[s][arm] for arm in ARMS] for s in seeds]
    indices = np.random.default_rng(580).integers(len(rows), size=(20000, len(rows)))

    def estimate(values):
        lo, hi = np.quantile(values[indices].mean(1), [0.025, 0.975])
        return dict(mean=round(float(values.mean()), 6), ci95=[round(float(x), 6) for x in (lo, hi)])

    def metric(getter):
        values = np.array([[getter(g) for g in block] for block in rows], dtype=float)
        base, cinder, eye, both = values.T
        return dict(means=dict(zip(ARMS, values.mean(0).round(6).tolist(), strict=True)),
                    eye_without_cinder=estimate(eye - base), eye_with_cinder=estimate(both - cinder),
                    both_vs_base=estimate(both - base), interaction=estimate(both - cinder - eye + base))

    combo = [block[3] for block in rows]
    capped = np.array([[block[arm]["win"] for arm in ARMS] for block in games.values()])
    all_interactions = capped @ np.array([1, -1, -1, 1])
    sensitivity = dict(blocks=len(capped), wins=capped.sum(0).tolist(),
                       interaction=float(all_interactions.mean()),
                       truncations={s: {k: g["truncation"] for k, g in games[s].items()
                                        if g["truncation"]} for s in dropped})
    return dict(capped=sensitivity, checkpoint=data["checkpoint"], mode=data["mode"], skipped=data["skipped"],
                dropped=dropped, blocks=len(rows), wins=metric(lambda g: g["win"]),
                floor=metric(lambda g: g["floor"]),
                act1=metric(lambda g: 1 in g["passes"]), act2=metric(lambda g: 2 in g["passes"]),
                both_arm={key: sum(g[key] for g in combo) for key in ("cinder", "eye", "together", "sequence")},
                runs_with_sequence=sum(g["sequence"] > 0 for g in combo),
                runs_with_both_in_hand=sum(g["together"] > 0 for g in combo),
                # Compact paired data for independent reanalysis, in ARMS order.
                arms=ARMS, columns=["win", "floor", "bosses_cleared", "cinder", "eye", "together", "sequence"],
                outcomes={s: [[g["win"], g["floor"], len(g["passes"]), g["cinder"], g["eye"],
                               g["together"], g["sequence"]] for g in block]
                          for s, block in zip(seeds, rows, strict=True)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    del result["outcomes"]
    print(json.dumps(result, indent=2))
