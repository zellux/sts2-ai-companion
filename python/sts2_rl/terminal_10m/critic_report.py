"""Join the blind ranking with plan outcomes after selection."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from .critic_review import load, shortlist, stable, ms, robust


def confirmations(path, expected):
    if not path.exists():
        return []
    groups = {}
    for trial in json.loads(path.read_text())["trials"]:
        key = trial["base"]
        blocks = groups.setdefault(key, {})
        if key not in expected or trial["errors"] or trial["block"] in blocks:
            raise ValueError("invalid confirmation block")
        blocks[trial["block"]] = trial
    summary = []
    for blocks in groups.values():
        if sorted(blocks) != [1,2,3,4]:
            raise ValueError("incomplete confirmation")
        row = blocks[1]
        pairs = Counter()
        for trial in blocks.values():
            a, b, c = trial["outcomes"]
            if a["scores"] != b["scores"]:
                raise ValueError("expected identical opening")
            for x, y in zip(a["scores"], c["scores"], strict=True):
                pairs[f"{x[0]}{y[0]}"] += 1
        summary.append(dict(seed=row["seed"], step=row["step"], act=row["act"],
                            checked=sum(t["checked"] for t in blocks.values()), pairs=pairs))
    return sorted(summary, key=lambda x:x["seed"])


def report(data, scores):
    rows, checked = load(data, scores)
    trials = json.loads((scores/"trials.json").read_text())
    extra = {r["base"]:r for r in trials["trials"]}
    expected = {r["base"] for group in shortlist(rows).values() for r in group}
    if set(extra) != expected or trials["checked"] != checked:
        raise ValueError("mismatched trials")
    original = {}
    with gzip.open(data/"ready/train.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            original[r["base"]] = r["replication"]["arms"]
    stats = {m:Counter() for m in ms.QUOTA}
    selected = []
    for r in rows:
        mode = r["mode"]
        counts = stats[mode]
        counts["total"] += 1
        if not r["scored"]:
            counts["unscored"] += 1
            continue
        counts["scored"] += 1
        if r["delta_pp"] > 0:
            counts["positive"] += 1
        if not stable(r):
            continue
        counts[r["source"]+"_stable"] += 1
        if r["source"] == "train":
            arms = original[r["base"]]
        elif r["base"] in extra:
            result = extra[r["base"]]
            arms = result["outcomes"]
            if result["errors"] or result["passed"] != robust(mode, arms):
                raise ValueError("trial mismatch")
            counts["controls_retested"] += 1
            counts["controls_passed"] += int(result["passed"])
        else:
            continue
        entry = dict(r, passed24=robust(mode, arms),
                     totals24=[ms.totals(a) for a in arms])
        entry.pop("base")
        for k in ("probability","delta_pp"):
            entry[k] = round(entry[k], 9)
        selected.append(entry)
    selected.sort(key=lambda x:(x["source"]!="train",not x["passed24"],-x["delta_pp"]))
    return dict(checked=checked, rechecked=sum(t["checked"] for t in extra.values()),
                stats=stats, cases=selected,
                confirmations=confirmations(scores/"confirmation.json", expected))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.data, args.scores), indent=2))
