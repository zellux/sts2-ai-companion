"""Shortlist stable Critic disagreements, then independently recheck closed-loop plans."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import combat
import torch
from . import multistep as ms, search_corpus as sc
from .critic_cases import WORLDS, OFFSET, aggregate
from .multi_collect import read
from .multi_publish import setup
from .multi_recheck import EXTRA, robust
from .search_index import restore_ids

LIMIT = 10


def features(row):
    worlds = row["worlds"]
    if len(worlds) != WORLDS or aggregate(worlds) != row["delta"]:
        raise ValueError("score mismatch")
    if row["delta"] is None:
        return None
    live = [w for w in worlds if w["status"] == "scored"]
    examples = Counter((w["actor"], w["candidate"]) for w in live)
    (actor, candidate), frequency = examples.most_common(1)[0]
    return dict(delta_pp=100*row["delta"][-1],
                favors=sum(w["candidate_values"][-1]>w["actor_values"][-1] for w in live),
                probability=mean(w["probability"] for w in live), actor=actor, candidate=candidate,
                example_worlds=frequency, root_change=live[0]["depth"]==0)


def stable(row):
    return row["delta_pp"] > 0 and row["favors"] >= 6


def load(data, scores):
    manifest = read_manifest(data)
    index = {}
    checked = 0
    for path in scores.glob("QMS1TRAIN*.json"):
        d = json.loads(path.read_text())
        if d["errors"]:
            raise ValueError(path)
        checked += d["checked"]
        for row in d["rows"]:
            index[row["base"]] = row
    rows = []
    for split in ("train", "controls"):
        path = data/"ready"/f"{split}.jsonl.gz"
        if sc.digest(path.read_bytes()) != manifest["sha256"][path.name]:
            raise ValueError(path)
        with gzip.open(path, "rt") as f:
            for r in map(json.loads, f):
                score = index.pop(r["base"])
                entry = {k:r[k] for k in ("mode","step","seed","base")}
                if any(score[k] != entry[k] for k in entry):
                    raise ValueError("source mismatch")
                summary = features(score)
                rows.append(dict(entry, source=split, scored=bool(summary), **(summary or {})))
    if index:
        raise ValueError("unexpected scores")
    return rows, checked


def read_manifest(data):
    return json.loads((data/"ready/manifest.json").read_text())


def shortlist(rows):
    return {mode: sorted((r for r in rows if r["mode"]==mode and r["source"]=="controls"
                          and r["scored"] and stable(r)), key=lambda x:(-x["delta_pp"], x["base"]))[:LIMIT]
            for mode in ms.QUOTA}


@torch.inference_mode()
def recheck(task):
    path, entry, block = task
    data = read(path)
    row, = [r for r in data["rows"] if r["base"]==entry["base"]]
    root = restore_ids(row)["state"]
    sc.checked = 0
    with combat.Combat() as engine:
        s = engine.run_reset(entry["seed"])
        for a in data["actions"][:row["step"]]:
            sc.encoder.guard(s)
            sc.checked += 1
            s = engine.run_step(a)
        if s != {k:v for k,v in root.items() if k!="_card_instances"}:
            raise ValueError("prefix mismatch")
        greedy = ms.best(sc.predict([root])[0])
        if greedy != ms.best(row["probs"]):
            raise ValueError("actor mismatch")
        if row["mode"] == "map":
            engine.run_save("root")
        first = row["first"]
        arms = ms.simulate(engine, row["mode"], root,
                           [(greedy,None),(first,None),(first,row["style"])],
                           row["base"]+OFFSET+WORLDS+block*EXTRA, EXTRA)
        if not arms:
            raise ValueError("incomplete trial")
        return dict(entry, block=block, outcomes=arms, passed=robust(row["mode"],arms),
                    checked=sc.checked, errors=0, act=root["act_index"]+1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","scores","weights"):
        p.add_argument(key, type=Path)
    p.add_argument("--confirm", nargs="+", help="Seed:step IDs from the shortlist")
    args = p.parse_args()
    config = setup(args.data)
    rows, checked = load(args.data, args.scores)
    ranked = shortlist(rows)
    selected = [r for group in ranked.values() for r in group]
    if args.confirm:
        selected = [r for r in selected if f"{r['seed']}:{r['step']}" in args.confirm]
        if len(selected) != len(args.confirm):
            raise ValueError("confirmation ID missing or ambiguous")
    blocks = range(1,5) if args.confirm else [0]
    tasks = [(args.data/"train"/(r["seed"]+".json.gz"), r, b) for r in selected for b in blocks]
    init = combat.ENGINE, args.scores, args.weights, config["weights"]
    sc.init(*init)
    with multiprocessing.get_context("spawn").Pool(8, initializer=sc.init, initargs=init) as pool:
        results = list(pool.imap_unordered(recheck, tasks))
    name = "confirmation.json" if args.confirm else "trials.json"
    (args.scores/name).write_text(json.dumps(dict(checked=checked, trials=results)))
    print(len(results), "rechecked", sum(r["passed"] for r in results), "passed")


if __name__=="__main__":
    main()
