"""Recheck fixed Benchmark A on shared completed seeds for the F10 branch."""
import json
from pathlib import Path

import numpy as np


def load(directory):
    base = Path("target") / directory
    rows = [r for path in sorted((base / "boost").glob("QB1FULL*.json"))
            for r in json.loads(path.read_bytes())]
    seeds = json.loads((base / "manifest.json").read_bytes())["fixed"]["A"]
    assert [r["seed"] for r in rows] == seeds == [f"QB1FULL{i:06d}" for i in range(2000)]
    summary = json.loads((base / "complete.json").read_bytes())
    return rows, dict(sha256=json.loads((base / "boost.source.json").read_bytes())["digest"],
                      fresh=summary["all"], fixed=summary["fixed"]["A"])


def compare(before, after):
    pairs = [(a["win"], b["win"]) for a, b in zip(before, after, strict=True)
             if not (a["trunc"] or b["trunc"])]
    n = len(pairs)
    gains, losses = pairs.count((0, 1)), pairs.count((1, 0))
    samples = np.random.default_rng(400).multinomial(
        n, [gains / n, losses / n, (n - gains - losses) / n], 50000)
    interval = np.quantile(100 * (samples[:, 0] - samples[:, 1]) / n, [.025, .975])
    return dict(n=n, wins_before=sum(a for a, b in pairs), wins_after=sum(b for a, b in pairs),
                gains=gains, losses=losses, delta_pp=100 * (gains - losses) / n,
                paired_bootstrap_95_pp=interval.tolist())


if __name__ == "__main__":
    parent, p = load("eval36_r800")
    first, a = load("eval_gamma1_r900")
    second, b = load("eval_gamma1_r1000")
    print(json.dumps(dict(F9_R800=p, F10_R100=a, F10_R200=b,
                          fixed_A_R100_to_R200=compare(first, second),
                          fixed_A_parent_to_R200=compare(parent, second)), indent=2))
