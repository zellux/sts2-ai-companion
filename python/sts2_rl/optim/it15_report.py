"""Aggregate paired runs and same-start replays without pooling different fight starts."""
from collections import defaultdict, Counter
import json
import numpy as np

from ..eval import _paired_ci
from .it15_combat import OUT, ARMS


def mean(values):
    return float(np.mean(values)) if values else None


def paired(diff):
    d = np.asarray(diff, dtype=int)
    return dict(**_paired_ci(d), gained=int((d > 0).sum()), lost=int((d < 0).sum()))


def entries(group):
    return dict(n=len(group), wins=sum(f["won"] for f in group),
                hp_loss_wins=mean([f["loss"] for f in group if f["won"]]),
                entry_potions=mean([len(f["potions"]) for f in group]),
                uses=sum(len(f["used"]) for f in group))


def replay(group):
    common = [f for f in group if f["won"] and f["greedy"]["won"]]
    return dict(n=len(group), greedy_wins=sum(f["greedy"]["won"] for f in group),
                searched_wins=sum(f["won"] for f in group),
                delta=paired([int(f["won"])-int(f["greedy"]["won"]) for f in group]),
                both_won=len(common),
                hp_saved_both_won=mean([f["greedy"]["loss"]-f["loss"] for f in common]),
                greedy_uses=sum(len(f["greedy"]["used"]) for f in group),
                search_uses=sum(len(f["used"]) for f in group))


def summarize(runs):
    fights = defaultdict(list)
    enemies = defaultdict(list)
    pathway = Counter()
    clears = []
    for run in runs:
        passed = [0, 0, 0]
        elite_spent = False
        for f in run["fights"]:
            act, room = f["act"], f["room"]
            fights[f"{act}_{room}"].append(f)
            if "greedy" in f:
                enemies[f["enemy"]].append(f)
            if room == "Boss":
                passed[act-1] = int(f["won"])
            if act == 3 and room == "Elite" and f["used"]:
                elite_spent = True
            if act == 3 and room == "Boss":
                pathway["entries"] += 1
                pathway["after_elite_use"] += int(elite_spent)
                pathway["under_two"] += int(len(f["potions"]) < 2)
                pathway["under_two_after_elite_use"] += int(len(f["potions"]) < 2 and elite_spent)
                pathway["empty"] += int(not f["potions"])
        assert passed[2] == int(run["won"])
        clears.append(passed)
    return dict(clears=np.sum(clears, axis=0).tolist(), act3_boss=dict(pathway),
                rooms={k: entries(v) for k, v in sorted(fights.items())},
                replays={k: replay(v) for k, v in sorted(enemies.items())},
                searched=sum(r["searched"] for r in runs), overrides=sum(r["overrides"] for r in runs)), np.array(clears)


def main():
    rows = [json.loads(line) for line in (OUT / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == 600
    for row in rows:
        for arm in ("boss", "both"):
            for base, current in zip(row["pure"]["fights"], row[arm]["fights"]):
                assert all(base[k] == current[k] for k in ("start", "potions", "enemy"))
                if "greedy" in current:
                    assert all(base[k] == v for k, v in current["greedy"].items())
                    break
    stats, wins, delta = {}, {}, {}
    for arm in ARMS:
        stats[arm], wins[arm] = summarize([r[arm] for r in rows])
    for a, b in (("boss","pure"), ("both","pure"), ("both","boss")):
        delta[a+"_minus_"+b] = [paired(d) for d in (wins[a]-wins[b]).T]
    report = dict(n=len(rows), prefix="S12DEV", arms=stats, paired_clears=delta)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
