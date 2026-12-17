"""Summarize non-overlapping It-12 paired batches and check unchanged trajectories."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean


def counts(rows):
    before = [r["baseline"]["victory"] for r in rows]
    after = [r["search"]["victory"] for r in rows]
    gained = sum(b and not a for a, b in zip(before, after, strict=True))
    lost = sum(before) + gained - sum(after)
    n = gained + lost
    tail = sum(comb(n, i) for i in range(min(gained, lost) + 1))
    return dict(games=len(rows), baseline=sum(before), search=sum(after), gained=gained, lost=lost,
                mcnemar_exact_two_sided=min(1.0, 2 * tail / (2 ** n)))


def summarize(reports):
    if len({(r["sha256"], r["worlds"], r["device"]) for r in reports}) != 1:
        raise ValueError("input reports must use the same model, budget and device")
    rows = [r for report in reports for r in report["games"]]
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("expected unique paired seeds")
    changed = []
    for r in rows:
        edits = [x for x in r["search_log"] if x["top"][0] != x["action"]]
        if edits:
            changed.append(r["seed"])
        elif r["baseline"] != r["search"]:
            raise ValueError(f"unexplained difference on {r['seed']}")
    logs = [x for r in rows for x in r["search_log"]]
    arrivals = [r for r in rows if "boss" in r]
    by_boss = {boss: counts([r for r in arrivals if r["boss"] == boss])
               for boss in sorted({r["boss"] for r in arrivals})}
    batches = [b for report in reports for b in report["batches"]]
    return dict(checkpoint=reports[0]["sha256"], worlds=reports[0]["worlds"],
                device=reports[0]["device"], overall=counts(rows), final_boss=counts(arrivals),
                by_boss=by_boss, panels=[counts(d["games"]) for d in reports],
                mean_cleared={a: mean(r[a]["cleared"] for r in rows) for a in ("baseline", "search")},
                seconds={a: sum(b[a] for b in batches) for a in ("prefix", "baseline", "search")},
                truncations={a: [r["seed"] for r in rows if r[a].get("truncation")]
                             for a in ("baseline", "search")},
                decisions=len(logs), invalid=sum(x["wins"] is None for x in logs),
                changes=sum(x["top"][0] != x["action"] for x in logs), changed_games=len(changed),
                flipped=[dict(seed=r["seed"], boss=r["boss"], gained=r["search"]["victory"])
                         for r in rows if r["baseline"]["victory"] != r["search"]["victory"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize([json.loads(p.read_text()) for p in args.reports]), indent=2))
