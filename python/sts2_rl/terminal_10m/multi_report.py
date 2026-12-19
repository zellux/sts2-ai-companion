"""Reconcile a local multi-step bundle and emit only aggregate comparisons."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import multistep as ms, search_corpus as sc
from .multi_collect import read
from .multi_publish import replication
from .search_index import read_rows


def summarize(rows, stage):
    n = sum(len(r[stage]["arms"][0]["scores"] if stage == "replication" else r[stage][0]["scores"])
            for r in rows)
    result = dict(roots=len(rows), worlds=n, runs=len({r["seed"] for r in rows}),
                  confirmed=sum(r["confirmed"] for r in rows),
                  changed_first_index=sum(r["first"] != ms.best(r["probs"]) for r in rows))
    for j, label in enumerate(("greedy", "first_only", "plan")):
        outcomes = [x for r in rows for x in (r[stage]["arms"] if stage == "replication"
                                               else r[stage])[j]["scores"]]
        result[label] = dict(wins=sum(x[0] for x in outcomes),
                             hp_sum=sum(x[1] for x in outcomes),
                             potions_sum=sum(x[2] for x in outcomes))
    return result


def report(out):
    ready = out / "ready"
    data = json.loads((ready/"manifest.json").read_text())
    audit, seeds = Counter(), {}
    for split in ("train", "test", "dev"):
        for path in (out/split).glob("*.json.gz"):
            s = read(path)["summary"]
            if s["seed"] in seeds or s["errors"] or s["split"] != split:
                raise ValueError(path)
            seeds[s["seed"]] = split
            audit.update(runs=1, checked=s["checked"], errors=s["errors"], truncated=int(bool(s["truncated"])))
            audit.update({"tried_"+k:v for k,v in s["tried"].items()})
            if split == "train":
                audit["extra_checked"] += replication(out, path)["checked"]
    data["audit"] = audit
    groups = defaultdict(lambda: defaultdict(list))
    unique = set()
    for path in ready.glob("*.jsonl.gz"):
        if sc.digest(path.read_bytes()) != data["sha256"][path.name]:
            raise ValueError(path)
        name = path.name.split(".")[0]
        split = "train" if name == "controls" else name
        for row in read_rows(path):
            key = row["mode"], row["fingerprint"]
            if key in unique or seeds[row["seed"]] != split:
                raise ValueError("duplicate root or split mismatch")
            unique.add(key)
            if split == "train":
                accepted = row["confirmed"] and row["replication"]["passed"]
                if accepted != (name == "train"):
                    raise ValueError("training filter mismatch")
                if accepted:
                    groups["selected_train"][row["mode"]].append(row)
            groups[split][row["mode"]].append(row)
    data["paired"] = {}
    for split in ("train", "dev", "test", "selected_train"):
        stage = "replication" if split == "selected_train" else "verify"
        data["paired"][split] = {}
        for mode in ms.QUOTA:
            rows = groups[split][mode]
            expected = (data["stats"]["train"].get(mode+"_published", 0)
                        if split == "selected_train" else data["stats"][split].get(mode, 0))
            if len(rows) != expected:
                raise ValueError((split, mode, len(rows), expected))
            data["paired"][split][mode] = summarize(rows, stage)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(report(parser.parse_args().out), indent=2))
