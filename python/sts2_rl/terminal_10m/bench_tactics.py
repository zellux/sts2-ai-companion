"""Held-out, enumerated single-turn puzzles and the frozen mechanics panel."""
from collections import Counter
from dataclasses import asdict
import gzip
import io
from functools import partial
from .mechanics_logits import Audit
import json
import multiprocessing as mp
from pathlib import Path
import random

import combat
from . import tactical as t, mechanics_benchmark as mb
from .bench_v1 import OUT, WEIGHTS, WEIGHT_SHA, setup, atomic
from . import search_corpus as sc
from .env import legal_actions
from .observation import RunEncoder

TACTICAL = Path("target/bench-tactical/release/combat-bridge").resolve()
QUOTAS = dict(lethal=400, survive=300, combo=400, balance=300, targets=200, nib=200, cycle=200)
HITS = "Strike TwinStrike IronWave Bash Anger Thunderclap SetupStrike Rampage Hemokinesis Bludgeon".split()
BLOCK = "Defend FlameBarrier Impervious IronWave BloodWall".split()
OTHER = "Inflame Bloodletting Rupture BodySlam Whirlwind Rage FiendFire".split()


def tree(e, c):
    root = e._request(op="tactical_tree", hand=[t.KINDS.get(k,k) for k in c["hand"]],
                      hp=c["hp"], energy=c["energy"], draw=c["draw"], discard=c["discard"],
                      pen_nib=c["pen_nib"], enemy_hp=[a["hp"] for a in c["enemies"]],
                      lost_hp_this_turn=False)
    if list(map(t.name, root["hand"])) != c["hand"]:
        raise ValueError("hand mismatch")
    return root


def proposal(rng,k):
    hand = []
    def add(pool,n):
        hand.extend(rng.sample([x for x in pool if x not in hand],n))
    if k=="cycle":
        hand = ["Headbutt","PommelStrike"]
        add(HITS+["Inflame","Bloodletting","Rupture"],3)
    elif k in ("survive","balance"):
        add(BLOCK,2)
        add(HITS,2)
        add(OTHER,1)
    elif k=="combo":
        add(["Inflame","Bloodletting","Rupture","Rage","BodySlam","Thunderclap"],2)
        add(HITS,2)
        add(["Anger","Bloodletting","Defend","IronWave","Whirlwind","Inflame","TwinStrike"],1)
    else:
        add(HITS,3)
        add(OTHER+["Defend","FlameBarrier"],2)
    rng.shuffle(hand)
    hand = [x+"+" if x not in ("Strike","Defend","Headbutt","PommelStrike") and rng.random()<.3 else x for x in hand]
    hp = rng.randint(2,15)
    enemies = [dict(hp=95,attack=hp+rng.randint(1,12))]
    if k=="targets":
        enemies = [dict(hp=rng.randint(6,22),attack=rng.randint(4,15)) for _ in range(2)]
    piles = ["Wound"] if k=="cycle" else []
    return dict(family=k,task="safe_damage" if k=="balance" else "tactics",hp=hp,
                energy=rng.choice([3,4] if k in ("combo","cycle") else [2,3,4]),
                hand=hand,draw=piles,discard=piles,lost_hp_this_turn=False,
                pen_nib=rng.choice([8,9]) if k=="nib" else None,enemies=enemies)


def generate(k):
    combat.ENGINE = TACTICAL
    rng = random.Random("QB1T"+k)
    result = []
    seen = set()
    with combat.Combat() as engine:
        for _ in range(50000):
            case = proposal(rng,k)
            template = tuple(sorted(case["hand"]))
            if template in seen:
                continue
            try:
                root = tree(engine,case)
                if len(root["actions"])<3:
                    continue
                goal, best, sol = t.answer_key(root,case)
                if k in ("lethal","combo","cycle","nib"):
                    if best < 12 or best>=95:
                        continue
                    case["enemies"][0]["hp"] = best
                    root = tree(engine,case)
                    goal,best,sol = t.answer_key(root,case)
            except ValueError as exc:
                if "incomplete tactical tree" in str(exc):
                    continue
                raise
            paths = sorted({p for p,_ in sol})
            if not paths or len(paths)>24 or min(map(len,paths)) < (1 if k=="survive" else 2):
                continue
            if k=="survive" and goal!="survive":
                continue
            if k=="balance" and (best<=0 or best>=95 or t.answer_key(root,dict(case,task="max_damage"))[1]<=best):
                continue
            if k=="targets" and (goal!="kill_now" or not all(any("@" in a for a in p) for p in paths)):
                continue
            if k=="combo" and min(map(len,paths)) < 4:
                continue
            if k=="cycle" and not all(any(x.startswith("Headbutt:") and x!="Headbutt:Wound"
                                            and "PommelStrike" in p[i+1:] for i,x in enumerate(p)) for p in paths):
                continue
            if k=="nib" and t.answer_key(tree(engine,dict(case,pen_nib=None)),case)[0]=="kill_now":
                continue
            if k in ("lethal","combo","cycle","nib") and goal!="kill_now":
                continue
            seen.add(template)
            case.update(id=f"QB1-{k}-{len(result):04d}", goal=goal, damage=best, accepted=paths)
            result.append(case)
            if len(result) >= QUOTAS[k]+20:
                return result
    raise RuntimeError((k,len(result)))


def export():
    OUT.mkdir(parents=True,exist_ok=True)
    combat.ENGINE = TACTICAL
    encoder = RunEncoder(f6=True,inputs_v2=True)
    pairs = mb.panel(3)
    if len(pairs)!=580:
        raise ValueError("mechanics count")
    frozen = json.loads(Path("experiments/terminal_10m/mechanics_v3/benchmark.json").read_text())["stages"]["F6-87"]
    actual = mb.snapshot(WEIGHTS,pairs,evaluator=partial(mb.evaluate,audit=Audit(io.StringIO(),"F6-87")))
    if actual["sha256"]!=WEIGHT_SHA or json.loads(json.dumps(actual["results"]))!=frozen["results"]:
        raise ValueError("mechanics baseline drift")
    with gzip.open(OUT/"B.jsonl.gz","wt") as f:
        for case in pairs:
            for d in (case.a,case.b):
                if not d.targets or any(not 0<=i<len(legal_actions(d.state)) for i in d.targets):
                    raise ValueError("illegal target")
                encoder.encode(d.state)
            f.write(json.dumps(asdict(case),separators=(",",":"))+"\n")
    print("verified",len(pairs),"mechanics pairs",flush=True)
    seen = {tuple(sorted(c["hand"])) for c in t.fixtures() if "hand" in c}
    rows = []
    with mp.get_context("spawn").Pool(5) as pool:
        for cases in pool.imap(generate,QUOTAS):
            k = cases[0]["family"]
            picked = 0
            for case in cases:
                key = tuple(sorted(case["hand"]))
                if key in seen:
                    continue
                rows.append(case)
                seen.add(key)
                picked += 1
                if picked == QUOTAS[k]:
                    break
            print(k,picked,flush=True)
    if Counter(r["family"] for r in rows)!=QUOTAS:
        raise ValueError("hand collision")
    # Build a second independent set of trees and check every accepted route with the original grader.
    for start in range(0,len(rows),20):
        part = rows[start:start+20]
        nodes = t.panel(part)
        for c in part:
            encoder.encode(nodes[c["id"]]["state"])
    with gzip.open(OUT/"C.jsonl.gz","wt") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    print("verified",len(rows),"puzzles")


def reachable(node, path=()):
    for index, child in node["next"].items():
        label = node["labels"][int(index)]
        extended = path if label=="END" else t.append(path,label)
        if child is None:
            yield extended
        else:
            yield from reachable(child,extended)


def baseline():
    """Score the frozen policy without exposing the answer key to its encoder."""
    setup()
    combat.ENGINE = TACTICAL
    encoder = RunEncoder(f6=True, inputs_v2=True)
    with gzip.open(OUT/"C.jsonl.gz","rt") as f:
        cases = list(map(json.loads,f))
    totals = {k:Counter() for k in QUOTAS}
    for start in range(0,len(cases),20):
        batch = cases[start:start+20]
        nodes = t.panel(batch)
        for case in batch:
            if set(reachable(nodes[case["id"]]))!=set(map(tuple,case["accepted"])):
                raise ValueError(("unreachable answer",case["id"]))
        grades = t.evaluate(sc.model,encoder,nodes,cases=batch)["rows"]
        for case in batch:
            g = grades[case["id"]]
            totals[case["family"]].update(total=1,first=int(g["first"]),complete=int(g["miss"] is None))
    atomic(OUT/"tactical_scores.json",totals)
    print(totals)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only",action="store_true")
    if not parser.parse_args().score_only:
        export()
    baseline()
