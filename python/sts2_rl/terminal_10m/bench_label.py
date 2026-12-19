"""Verify replay prefixes and estimate frozen-policy outcomes using paired futures."""
import argparse
from collections import defaultdict, Counter
import json
import math
import multiprocessing as mp

import torch
from combat import Combat
from . import search_corpus as sc
from .bench_v1 import OUT, setup, atomic, category
from .bench_select import options
from .critic_cases import forward
from .env import legal_actions
from .search_index import read_rows

N = 8
LIMIT = 1200


def arms(k, s, p):
    acts = legal_actions(s)
    ids = sorted(options(k,s), key=p.__getitem__, reverse=True)
    if k=="shop":
        ids = sorted(ids+[i for i,a in enumerate(acts) if a["type"]=="proceed"],
                     key=p.__getitem__, reverse=True)
    if k=="draft":
        pick = next(i for i in ids if acts[i]["type"]=="pick_card")
        skip = next(i for i in ids if acts[i]["type"]=="skip_reward"
                    and acts[i]["reward_index"]==acts[pick]["reward_index"])
        return [pick,skip]
    if k=="remove":
        ids = [ids[0]]+[i for i in ids[1:] if acts[i]["card"]!=acts[ids[0]]["card"]]
    return ids[:2]


def estimate(results, macro):
    if None in results:
        return dict(status="truncated")
    if macro:
        diffs = [a-b for a,b in zip(results[::2],results[1::2])]
        a,b = diffs.count(1),diffs.count(-1)
        n = a+b
        prob = min(1,2*sum(math.comb(n,j) for j in range(min(a,b)+1))/2**n)
        return dict(delta=sum(diffs)/len(diffs), paired_p=prob, better=a, worse=b,
                    status=("first" if a>b else "second") if prob<.05 else "unresolved")
    n = len(results)
    v = sum(results)/n
    z = 1.96
    width = z*math.sqrt(v*(1-v)/n+z*z/(4*n*n))
    return dict(rate=v, wilson95=[max(0,min(1,(v+z*z/(2*n)+d)/(1+z*z/n))) for d in (-width,width)],
                status="estimate")


def simulate(e,row):
    s = row["state"]
    macro = row["panel"]=="E"
    p,v = forward([s])[0]
    moves = arms(row["kind"],s,p) if macro else [p.index(max(p))]
    if len(moves)!=(2 if macro else 1):
        raise ValueError("missing alternative")
    seeds = [int(sc.digest(f'QB1/{row["fingerprint"]}/{i}'.encode())[:15],16) for i in range(N)]
    actions = moves*N
    size = len(actions)
    e.run_save("root")
    e.runs_fork("root",size)
    parents = [s]*size
    mapped = [False]*size
    results = [None]*size
    stops = [None]*size
    ids = list(range(size))
    for step in range(LIMIT):
        cmds = [None]*size
        for i in ids:
            cmd = dict(index=actions[i])
            seed = seeds[i//len(moves)]
            if step==0 and s["phase"]=="combat":
                cmd["combat_seed"] = seed
            if parents[i]["phase"]=="map" and not mapped[i]:
                cmd["reseed"] = seed+1
                mapped[i] = True
            cmds[i] = cmd
        states = e.runs_step(cmds)
        active = []
        for i in ids:
            nxt = states[i]
            if "reseed" in cmds[i] and not nxt.pop("reseed_ok"):
                raise ValueError("map reseed failed")
            phase = nxt["phase"]
            passed = macro and nxt["act_index"]>s["act_index"]
            if phase in ("victory","game_over") or passed or step+1==LIMIT:
                if passed or phase in ("victory","game_over"):
                    results[i] = int(passed or phase=="victory")
                stops[i] = [phase,nxt["total_floor"],step+1]
            else:
                sc.encoder.advance(parents[i],nxt)
                active.append(i)
        if not active:
            break
        parents, ids = states,active
        for i,probs in zip(ids,sc.predict([states[i] for i in ids]),strict=True):
            actions[i] = probs.index(max(probs))
    return dict(fingerprint=row["fingerprint"], moves=moves, policy=p, values=v, worlds=seeds,
                mapped=mapped, stops=stops, outcomes=results, **estimate(results,macro))


@torch.inference_mode()
def verify(job):
    seed, rows = job
    path = OUT/"labels"/(seed+".json")
    rows.sort(key=lambda r:r["step"])
    keys = [r["fingerprint"] for r in rows]
    if path.exists():
        data = json.loads(path.read_text())
        if data["keys"]!=keys or data["N"]!=N:
            raise ValueError("stale labels")
        saved = {r["fingerprint"]:r for r in data["labels"]}
        if all(r["panel"]!="E" or arms(r["kind"],r["state"],saved[key]["policy"])==saved[key]["moves"]
               for r,key in zip(rows,keys,strict=True)):
            return data["counts"]
    sc.checked = 0
    sc.model.value_logits = True
    prefix = json.loads((OUT/"runs"/(seed+".json")).read_text())["actions"]
    labels = []
    with Combat() as e:
        s = e.run_reset(seed)
        prev, pos = None,0
        for row in rows:
            while pos<row["step"]:
                sc.encoder.guard(s)
                sc.checked += 1
                nxt = e.run_step(prefix[pos])
                sc.encoder.advance(s,nxt)
                prev, s = s["phase"],nxt
                pos += 1
            root = s
            if row["extra"]:
                e.run_save("restore")
                for a in row["extra"]:
                    root = e.run_step(a)
            if root!=row["state"] or sc.fingerprint(sc.encoder.encode(root))!=row["fingerprint"]:
                raise ValueError((seed,pos,"root mismatch"))
            sc.checked += 1
            if row["panel"]=="D":
                if category(root,prev)!=row["kind"]:
                    raise ValueError("combat entry")
            else:
                labels.append(simulate(e,row))
            if row["extra"] and e.run_load("restore")!=s:
                raise ValueError("restore")
    counts = dict(checked=sc.checked,errors=0,roots=len(rows),labels=len(labels))
    atomic(path,dict(keys=keys,labels=labels,counts=counts,N=N))
    return counts


def jobs():
    groups = defaultdict(list)
    for panel in "EFD":
        for r in read_rows(OUT/(panel+".jsonl.gz")):
            groups[r["seed"]].append(r)
    return sorted(groups.items(),key=lambda x:-sum(1 if r["panel"]=="E" else 2 if r["panel"]=="F" else 0 for r in x[1]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=13)
    args = parser.parse_args()
    init = setup()
    (OUT/"labels").mkdir(exist_ok=True)
    stats = Counter()
    with mp.get_context("spawn").Pool(args.workers,initializer=sc.init,initargs=init) as pool:
        for i,c in enumerate(pool.imap_unordered(verify,jobs()),1):
            stats.update(c)
            if i%10==0:
                print(i,dict(stats),flush=True)
    print("finished",dict(stats))
