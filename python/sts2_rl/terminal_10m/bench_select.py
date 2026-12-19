"""Replay pool trajectories and stratify evaluation roots without outcome selection."""
from collections import Counter, defaultdict
import gzip
import json
import multiprocessing as mp
import random
import time

import torch
from combat import Combat
from .bench_v1 import OUT, CAPS, setup, category, seed_for
from . import search_corpus as sc
from .critic_cases import forward
from .env import legal_actions
from .search_index import restore_ids

GROUPS = dict(D=list(CAPS)[:5], E=list(CAPS)[5:11], F=list(CAPS)[11:])


def panel(i):
    return "DEF"[0 if i%10 < 6 else 1 if i%10 < 8 else 2]


def options(k, s):
    actions = legal_actions(s)
    types = dict(route=["choose_node"], draft=["pick_card","skip_reward","card_alternative"],
                 shop=["buy_card","buy_potion","buy_relic","remove_card"],
                 rest=["rest_option"], event=["event_option"], remove=["select_card"])
    return [i for i,a in enumerate(actions) if a["type"] in types[k]
            and (a["type"]!="skip_reward" or a.get("reward_kind")=="card")]


def disagreement(e, s):
    # Probe only decision-time information. The later label simulations use different worlds.
    p, _ = forward([s])[0]
    indices = sorted(range(len(p)), key=p.__getitem__, reverse=True)[:4]
    snaps = e.search_init(indices, source="run", worlds=1, seed_base=71, perfect=False)
    if any(not c or c["status"] not in ("play","decision") for c in snaps):
        return None
    estimates = [v[-1] for _,v in forward([sc.branch_state(s,c) for c in snaps])]
    best = max(range(len(indices)), key=estimates.__getitem__)
    if best and estimates[best]-estimates[0] > .001:
        return dict(actor=indices[0], critic=indices[best], moves=indices, v5=estimates)


@torch.inference_mode()
def replay(i):
    seed, group = seed_for(i), panel(i)
    dest = OUT/"pool"/(seed+".gz")
    if dest.exists():
        return {}
    path = OUT/"runs"/(seed+".json")
    for _ in range(1200):
        if path.exists():
            break
        time.sleep(1)
    data = json.loads(path.read_text())
    if data["end"] == "step_limit":
        return {}
    sc.checked = 0
    sc.model.value_logits = True
    rng = random.Random(seed+"roots")
    samples, counts = defaultdict(list), Counter()
    prefix = []
    def add(k, state, extra=(), **details):
        counts[k] += 1
        limit = 3 if k in ("draft","danger","natural","macro","boss") else 2
        idx = len(samples[k]) if len(samples[k]) < limit else rng.randrange(counts[k])
        if idx >= limit:
            return
        row = dict(seed=seed, panel=group, kind=k, step=len(prefix), extra=extra, state=state, **details)
        if idx == len(samples[k]):
            samples[k].append(row)
        else:
            samples[k][idx] = row

    with Combat() as e:
        s = e.run_reset(seed)
        prev = None
        for a in data["actions"]:
            sc.encoder.guard(s)
            sc.checked += 1
            k = category(s, prev)
            actions = legal_actions(s)
            if group=="D" and k in GROUPS["D"]:
                add(k,s)
            if group=="E":
                if k in GROUPS["E"] and len(options(k,s)) >= 2:
                    add(k,s)
                if not samples["remove"] or len(samples["remove"])<2:
                    for j, choice in enumerate(actions):
                        if choice["type"]=="remove_card":
                            e.run_save("remove")
                            child = e.run_step(j)
                            sc.encoder.guard(child)
                            sc.checked += 1
                            if category(child,s["phase"])=="remove":
                                add("remove",child,(j,))
                            if e.run_load("remove") != s:
                                raise ValueError("shop restore mismatch")
                            break
            if group=="F" and len(actions)>=2:
                add("natural",s)
                if k in GROUPS["E"]:
                    add("macro",s)
                if s["phase"]=="combat":
                    c = s["combat"]
                    if k in ("boss1","boss2","boss3"):
                        add("boss",s)
                    if c["player"]["hp"] <= .35*c["player"]["max_hp"]:
                        add("danger",s)
                    if not samples["disagreement"] and c["status"]=="play" and len(actions)>=3:
                        gap = disagreement(e,s)
                        if gap:
                            add("disagreement",s,probe=gap)
            nxt = e.run_step(a)
            sc.encoder.advance(s,nxt)
            prev, s = s["phase"],nxt
            prefix.append(a)
        if s["phase"]!=data["end"]:
            raise ValueError("non-reproducible trajectory")
    rows = [r for group_rows in samples.values() for r in group_rows]
    for row in rows:
        row["fingerprint"] = sc.fingerprint(sc.encoder.encode(row["state"]))
    tmp = dest.with_suffix(".part")
    with gzip.open(tmp,"wt",compresslevel=2) as f:
        json.dump(dict(rows=rows, checked=sc.checked, errors=0),f,separators=(",",":"))
    tmp.replace(dest)
    return Counter(r["kind"] for r in rows)


def prior_fingerprints():
    prior = set()
    for split in ("train","controls","dev","test"):
        with gzip.open("target/multi_v1/ready/"+split+".jsonl.gz","rt") as f:
            for r in map(json.loads,f):
                prior.add(r["fingerprint"])
                for path in r["paths"]:
                    for item in path:
                        if isinstance(item,dict):
                            prior.add(sc.fingerprint(sc.encoder.encode(restore_ids(item)["state"])))
    return prior


def choose():
    samples, prior = defaultdict(list), prior_fingerprints()
    for path in sorted((OUT/"pool").glob("*.gz")):
        with gzip.open(path,"rt") as f:
            for r in json.load(f)["rows"]:
                samples[r["kind"]].append(r)
    print("available", {k:len(v) for k,v in samples.items()}, flush=True)
    seen, chosen = set(prior), defaultdict(list)
    for k in sorted(CAPS, key=lambda k:len(samples[k])/CAPS[k]):
        rng = random.Random("QB1"+k)
        rng.shuffle(samples[k])
        per_seed = Counter()
        for limit in range(1,4):
            for r in samples[k]:
                if len(chosen[k]) == CAPS[k]:
                    break
                if per_seed[r["seed"]] >= limit or r["fingerprint"] in seen:
                    continue
                seen.add(r["fingerprint"])
                per_seed[r["seed"]] += 1
                chosen[k].append(r)
        if len(chosen[k]) != CAPS[k]:
            raise ValueError((k,len(chosen[k]),CAPS[k]))
    for group, kinds in GROUPS.items():
        with gzip.open(OUT/(group+".jsonl.gz"),"wt") as f:
            for k in kinds:
                for r in chosen[k]:
                    f.write(json.dumps(r,separators=(",",":"))+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1100)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    init = setup()
    (OUT/"pool").mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(args.workers, initializer=sc.init, initargs=init) as pool:
        total = Counter()
        for i,counts in enumerate(pool.imap_unordered(replay, range(args.runs))):
            total.update(counts)
            if i%100==99:
                print(i+1,dict(total),flush=True)
    choose()
