"""Generate frozen A0 evaluation seeds and replayable, guarded reference runs."""
import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import torch
from combat import Combat
from . import search_corpus as sc
from .env import FullRunEnv, legal_actions
from .evaluate import load_split
from .f7 import preflight

OUT = Path("target/benchmark_v1")
WEIGHTS = Path("target/v3weights/tier-087.pt")
WEIGHT_SHA = "9ebb7b06b0259941f591272fd7ff258c1037d64d12b55b136c5d637a08bcb6d9"
CAPS = dict(monster=500, elite=500, boss1=250, boss2=300, boss3=450,
            draft=600, route=400, shop=300, remove=200, rest=300, event=200,
            natural=300, danger=200, boss=200, macro=200, disagreement=100)


def atomic(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    tmp.replace(path)


def setup():
    OUT.mkdir(exist_ok=True, parents=True)
    engine, protocol = preflight()
    version = dict(model=WEIGHT_SHA, protocol=protocol, engine=sc.digest(Path(engine).read_bytes()),
                   character="Ironclad", ascension=0, act1="Overgrowth", quotas=CAPS)
    path = OUT/"config.json"
    if path.exists() and json.loads(path.read_text()) != version:
        raise ValueError("incompatible benchmark directory")
    atomic(path, version)
    init = engine, OUT, WEIGHTS, WEIGHT_SHA
    sc.init(*init)
    return init


def seed_for(i):
    return f"QB1POOL{i:06d}"


def lock(n):
    held = {s.upper() for k in ("dev","test","milestone") for s in load_split(k)[0]}
    full = [f"QB1FULL{i:06d}" for i in range(2000)]
    pool = [seed_for(i) for i in range(n)]
    if len(set(full+pool)) != len(full)+n or held.intersection(full+pool):
        raise ValueError("seed overlap")
    atomic(OUT/"full.json", full)


def category(s, previous):
    actions = legal_actions(s)
    if s["phase"] == "combat":
        if previous != "combat":
            room = s["combat"]["room"].lower()
            return "boss"+str(s["act_index"]+1) if room=="boss" else room
        return None
    types = Counter(a["type"] for a in actions)
    if types["pick_card"] and any(a["type"]=="skip_reward" and a.get("reward_kind")=="card" for a in actions):
        return "draft"
    if types["choose_node"] >= 2:
        return "route"
    if types["rest_option"] >= 2:
        return "rest"
    if types["event_option"] >= 2:
        return "event"
    if sum(types[t] for t in ("buy_card","buy_relic","buy_potion")) >= 2:
        return "shop"
    if sum(a.get("purpose")=="remove" and a["type"]=="select_card" for a in actions)>=2:
        return "remove"


@torch.inference_mode()
def collect(i):
    seed = seed_for(i)
    sc.checked = 0
    counts = Counter()
    actions = []
    with Combat() as engine:
        env = FullRunEnv(engine)
        t = env.reset(seed)
        previous = None
        while not t.done:
            s = t.state
            p, = sc.predict([s])
            k = category(s, previous)
            if k:
                counts[k] += 1
            if any(a["type"]=="remove_card" for a in legal_actions(s)):
                counts["removable"] += 1
            a = p.index(max(p))
            actions.append(a)
            t = env.step(a)
            sc.encoder.advance(s, t.state)
            previous = s["phase"]
    if t.truncation and t.truncation != "step_limit":
        raise ValueError((seed,t.truncation))
    data = dict(seed=seed, actions=actions, counts=counts, checked=sc.checked, errors=0, end=t.truncation or t.state["phase"])
    atomic(OUT/"runs"/(seed+".json"),data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=1100)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    init = setup()
    lock(args.runs)
    (OUT/"runs").mkdir(exist_ok=True)
    pending = [i for i in range(args.runs) if not (OUT/"runs"/(seed_for(i)+".json")).exists()]
    stats = Counter()
    with mp.get_context("spawn").Pool(args.workers, initializer=sc.init, initargs=init) as pool:
        for row in pool.imap_unordered(collect, pending):
            stats.update(row["counts"])
            stats.update(runs=1, checked=row["checked"], errors=row["errors"])
            if stats["runs"] % 20 == 0:
                print(dict(stats), flush=True)
    print("finished",dict(stats))


if __name__ == "__main__":
    main()
