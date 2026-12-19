"""Blindly score the first divergence of two existing plans on fresh paired worlds."""
import argparse
from collections import defaultdict
import gzip
import json
import multiprocessing
from pathlib import Path

import combat
import torch
from . import multistep as ms, search_corpus as sc
from .env import legal_actions
from .multi_collect import read
from .multi_publish import setup
from .observation import collate
from .search_index import restore_ids

WORLDS = 8
OFFSET = 1000  # Beyond discovery, verification and replication.


def action_name(s, index):
    a = legal_actions(s)[index]
    if a["type"] == "play":
        card = s["combat"]["hand"][a["slot"]]
        return f'{card["kind"]}{"+" if card["upgraded"] else ""}@{a["target"]}'
    if a["type"] == "choose_node":
        return f'{a["point_type"]}@{a["row"]},{a["col"]}'
    return a.get("potion_kind", a.get("kind", a.get("card", {}).get("kind", a["type"])))


def forward(states):
    obs = [sc.encoder.encode(s) for s in states]
    sc.checked += len(obs)
    policy, logits = sc.model(collate(obs, torch.device("cpu")))
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite critic")
    return [(p[:len(legal_actions(s))], v) for s, p, v in
            zip(states, policy.probs.tolist(), logits.sigmoid().tolist(), strict=True)]


def successor(parent, snap, macro):
    if macro:
        sc.encoder.advance(parent, snap)
        return snap
    return sc.branch_state(parent, snap)


def score(engine, root, mode, first, style, base, greedy):
    macro = mode == "map"
    if macro:
        engine.run_save("root")
        engine.runs_fork("root", WORLDS*2)
        snaps = engine.runs_step([dict(reseed=base+w, index=i)
                                  for w in range(WORLDS) for i in (greedy, first)])
        if not all(s.pop("reseed_ok") for s in snaps):
            raise ValueError("map reseed failed")
    else:
        snaps = engine.search_init([greedy, first], source="run", worlds=WORLDS,
                                   seed_base=base, perfect=False)
    parents = [root]*WORLDS
    forks = [0]*WORLDS
    results = [None]*WORLDS
    decisions = [None]*WORLDS
    if first != greedy:
        decisions = [dict(depth=0, actor=action_name(root, greedy), candidate=action_name(root, first),
                          action=first, greedy=greedy)]*WORLDS
    for depth in range(901 if macro else 161):
        batch, jobs = [], []
        for w in range(WORLDS):
            if results[w] is not None:
                continue
            a, b = snaps[2*w:2*w+2]
            if any(ms.finish(mode, s, root) is not None for s in (a,b)):
                results[w] = dict(status="terminal" if decisions[w] else "same")
                continue
            if not decisions[w] and ({k:v for k,v in a.items() if k!="snapshot_id"} !=
                                     {k:v for k,v in b.items() if k!="snapshot_id"}):
                raise ValueError("paired states disagree before divergence")
            for j, snap in enumerate((a,b) if decisions[w] else (a,)):
                batch.append(successor(parents[w], snap, macro))
                jobs.append((w,j))
        if not batch:
            return results
        commands = [None]*(2*WORLDS)
        for (w,j), s, (p, values) in zip(jobs, batch, forward(batch), strict=True):
            if decisions[w]:
                if not j:
                    results[w] = dict(decisions[w], status="scored", actor_values=values)
                else:
                    results[w]["candidate_values"] = values
                continue
            parents[w] = s
            delta = 0 if macro else s["combat"]["round"]-root["combat"]["round"]
            move, targeted = ms.continuation(mode, style, s, p, delta, forks[w])
            forks[w] += int(targeted)
            top = ms.best(p)
            if top != move:
                decisions[w] = dict(depth=depth+1, actor=action_name(s, top), candidate=action_name(s, move),
                                    action=move, greedy=top, probability=p[move])
            for side, i in enumerate((top,move)):
                commands[2*w+side] = dict(index=i) if macro else i
        if all(x is not None for x in results):
            return results
        snaps = engine.runs_step(commands) if macro else engine.search_step(commands)
    raise ValueError("missing divergence within collection limit")


def aggregate(worlds):
    scored = [x for x in worlds if x["status"] == "scored"]
    if any(x["status"] == "terminal" for x in worlds) or not scored:
        return None
    # An identical rollout contributes zero, not an extra opportunity to select.
    return [sum(x["candidate_values"][k]-x["actor_values"][k] for x in scored)/len(worlds)
            for k in range(5)]


@torch.inference_mode()
def run_seed(task):
    path, keys = task
    sc.checked = 0
    sc.model.value_logits = True
    data = read(path)
    seed = data["summary"]["seed"]
    with combat.Combat() as engine:
        current = engine.run_reset(seed)
        cursor, records = 0, []
        for r in data["rows"]:
            key = (r["mode"], r["base"])
            if key not in keys:
                continue
            root = restore_ids(r)["state"]
            while cursor < r["step"]:
                sc.encoder.guard(current)
                sc.checked += 1
                current = engine.run_step(data["actions"][cursor])
                cursor += 1
            if current != {k:v for k,v in root.items() if k != "_card_instances"}:
                raise ValueError("replay mismatch")
            (p, _), = forward([root])
            top = ms.best(p)
            if top != ms.best(r["probs"]) or sc.fingerprint(sc.encoder.encode(root)) != keys[key]:
                raise ValueError("policy or input mismatch")
            worlds = score(engine, root, r["mode"], r["first"], r["style"], r["base"]+OFFSET, top)
            for w in worlds:
                if w.get("depth")==0:
                    w["probability"]=p[r["first"]]
            records.append(dict(seed=seed, mode=r["mode"], step=cursor, base=r["base"],
                                delta=aggregate(worlds), worlds=worlds))
    if len(records)!=len(keys):
        raise ValueError("missing root")
    return dict(seed=seed, checked=sc.checked, errors=0, rows=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    config = setup(args.data)
    ready = args.data/"ready"
    manifest = json.loads((ready/"manifest.json").read_text())
    keys = defaultdict(dict)
    for split in ("train","controls"):
        path = ready/f"{split}.jsonl.gz"
        if sc.digest(path.read_bytes()) != manifest["sha256"][path.name]:
            raise ValueError(path)
        with gzip.open(path, "rt") as f:
            for r in map(json.loads, f):
                keys[r["seed"]][r["mode"], r["base"]] = r["fingerprint"]
    args.out.mkdir(exist_ok=True, parents=True)
    tasks = [(args.data/"train"/(seed+".json.gz"), group) for seed,group in sorted(keys.items())]
    init = combat.ENGINE, args.out, args.weights, config["weights"]
    sc.init(*init)
    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=sc.init, initargs=init) as pool:
        for result in pool.imap_unordered(run_seed, tasks):
            (args.out/(result["seed"]+".json")).write_text(json.dumps(result))
            print(result["seed"], result["checked"], "checked, 0 errors", flush=True)


if __name__=="__main__":
    main()
