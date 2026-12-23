"""Cache local action choices and compare only exact checkpoint lags."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import disagreement as d

ROOT = d.ev.ROOT / "policy"


def compare(old, new):
    if old["trace"] != new["trace"]:
        raise ValueError("reference changed")
    n, diff, games = Counter(), Counter(), set()
    for (i, phase, a), (j, other, b) in zip(old["actions"], new["actions"], strict=True):
        if (i, phase) != (j, other):
            raise ValueError("decision alignment mismatch")
        n[phase] += 1
        if a != b:
            diff[phase] += 1
            games.add(i)
    return dict(changed=len(games), phases={p: [diff[p], n[p]] for p in sorted(n)})


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def run(r):
    reference = json.loads(Path(__file__).with_name("disagreement-35.json").read_bytes())
    engine, digest = d.ev.f7.preflight()
    base_sha, base = d.weights(0, digest)
    sha, model = d.weights(r, digest, captured=r != 35)
    if base_sha != reference["reference"]:
        raise ValueError("wrong R0")
    with ProcessPoolExecutor(3, mp_context=d.ev.mp.get_context("spawn"), initializer=d.init,
                             initargs=(engine, base, model)) as pool:
        levels = dict(zip(map(str, d.LEVELS), pool.map(partial(d.probe, cache=True), d.LEVELS), strict=True))
    if any(v["trace"] != reference["levels"][a]["trace"] for a, v in levels.items()):
        raise ValueError("R0 trajectory mismatch")
    save(ROOT / f"choices-{r}.json", dict(round=r, sha=sha, levels=levels))
    for lag in (10, 50):
        path = ROOT / f"choices-{r-lag}.json"
        if not path.exists():
            continue
        prior = json.loads(path.read_bytes())
        if prior["round"] != r-lag:
            raise ValueError("wrong comparison checkpoint")
        scores = {a: compare(prior["levels"][a], v) for a, v in levels.items()}
        save(ROOT / f"lag-{lag}-{r}.json", dict(round=r, previous=r-lag, sha=sha,
             previous_sha=prior["sha"], reference=base_sha, levels=scores))


if __name__ == "__main__":
    run(int(sys.argv[1]))
