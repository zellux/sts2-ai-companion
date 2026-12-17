"""Paired differences in combat outcomes, resampling source runs as clusters."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def describe(rows):
    seeds, ids = np.unique([r["seed"] for r in rows], return_inverse=True)
    n = len(rows)
    x = np.array([[[a[m] for m in ("turn_hp", "hp", "win")] for a in r["results"]] for r in rows])
    x[:, :, 2] *= 100
    counts = np.bincount(ids)
    weights = np.random.default_rng(580).multinomial(len(seeds), np.ones(len(seeds))/len(seeds), 10000)
    denom = (weights @ counts)[:, None]

    def contrast(a, b):
        delta = x[:, a] - x[:, b]
        totals = np.zeros((len(seeds), 3))
        np.add.at(totals, ids, delta)
        lo, hi = np.quantile(weights @ totals / denom, [.025, .975], axis=0)
        return dict(mean=delta.mean(0).round(4).tolist(), low=lo.round(4).tolist(), high=hi.round(4).tolist(),
                    more=(delta > 0).sum(0).tolist(), less=(delta < 0).sum(0).tolist())

    return dict(n=n, seeds=len(seeds), wins=(x[:, :, 2] > 0).sum(0).tolist(),
                means=x.mean(0).round(4).tolist(), order=contrast(3, 4),
                cinder_vs_eye=contrast(1, 2), ce_vs_free=contrast(3, 0), ec_vs_free=contrast(4, 0))


def report(data):
    rows = [r for r in data["rows"] if all(a["win"] is not None for a in r["results"])]
    assert len({(r["seed"], r["floor"]) for r in rows}) == len(rows)
    # Identical forced prefixes should lead to identical rollouts under greedy inference.
    for r in rows:
        for j, key in [(1, "ce"), (2, "ec")]:
            if not r[key+"_legal"] or r.get("natural_"+key):
                assert r["results"][j] == r["results"][j+2], r
    results = dict(checkpoint=data["checkpoint"], runs=data["seeds"], capped=data["capped"],
                   incomplete=len(data["rows"])-len(rows), arms=data["arms"],
                   metrics=["turn_hp", "end_hp", "win_pp"], first=dict(Counter(r["first"] for r in rows)),
                   counts={k: sum(bool(r.get(k)) for r in rows) for k in
                           ("eye_exhausted", "cinder_kill", "ce_legal", "ec_legal", "natural_ce", "natural_ec")})
    results["free_ce"] = sum(r["first"] == "Cinder" and r.get("natural_ce", False) for r in rows)
    results["free_ec"] = sum(r["first"] == "EvilEye" and r.get("natural_ec", False) for r in rows)
    results["free_cinder_then_eye_legal"] = sum(r["first"] == "Cinder" and r["ce_legal"] for r in rows)
    for label, subset in [
            ("all", rows),
            ("both_orders", [r for r in rows if r["ce_legal"] and r["ec_legal"]]),
            ("eye_lost", [r for r in rows if r["eye_exhausted"]]),
            ("incoming", [r for r in rows if r["attack"] > r["block"]]),
            ("large_attack", [r for r in rows if r["attack"] - r["block"] > 8])]:
        if subset:
            results[label] = describe(subset)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    stats = report(data)
    args.output.write_text(json.dumps(stats, indent=2) + "\n")
