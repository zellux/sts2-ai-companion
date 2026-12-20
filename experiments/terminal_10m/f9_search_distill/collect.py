"""Collect F8-R120 search corrections and retention examples for F9 A."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import multiprocessing as mp

import torch
import numpy as np
from combat import Combat
from sts2_rl.terminal_10m import f7
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate
from sts2_rl.terminal_10m.env import legal_actions

OUT = Path(".")
WEIGHT = Path("../terminal_10m_f8/tier-120.pt")
CPU = torch.device("cpu")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def init(engine, contract):
    global model, enc, guard
    torch.set_num_threads(1)
    guard = f7.configure(engine,OUT)
    enc = RunEncoder(f6=True,event_offers=True,guard=guard)
    p = torch.load(WEIGHT,map_location="cpu",weights_only=True)
    cfg = p["settings"]
    check((cfg["arm"],p["updates"],p["input_version"],cfg["input_version"],cfg["vocabulary_sha256"],
           cfg["multi_head_goals"],cfg["gamma"])==("F8",120,3,3,contract,[-101,-202,-102,-203,-1],.996),"F8 contract")
    model = RunTransformer(enc,num_value_heads=5)
    model.load_state_dict(p["model"],strict=True)
    model.eval().requires_grad_(False)


def main_policy(states):
    p,v = model(collate([enc.encode(s) for s in states],CPU))
    check(torch.isfinite(v).all().item(),"critic")
    return [np.asarray(row[:len(legal_actions(s))]) for row,s in zip(p.probs.tolist(),states,strict=True)],v.tolist()


def final(s):
    return s["phase"]=="combat" and s["act_index"]==2 and s["combat"]["room"]=="Boss"


def advance(e,s,a):
    check(0<=a<len(legal_actions(s)),"invalid action")
    nxt = e.run_step(int(a))
    enc.advance(s,nxt)
    return nxt


import gzip, pickle, random, os
WORLDS, DEPTH = 4, 8
def look(e,s,p,step,stats):
    order = np.argsort(-p,kind="stable")
    best = int(order[0])
    if len(order)<2 or p[best]>=.9 or p[order[1]]<=1e-4:
        return best,None
    choices = list(map(int,order[:2]))
    stats["searches"]+=1
    # Independent of the real seed, snapshot id, RNG and hidden cards. World-major pairs.
    e.run_save("search")
    size = 2*WORLDS
    e.runs_fork("search",size)
    cmds = [dict(combat_seed=710009+step*101+j//2,index=choices[j%2]) for j in range(size)]
    parents = [s]*size
    score = np.full(size,np.nan)
    stats["branches"]+=size
    for ply in range(DEPTH):
        snaps = e.runs_step(cmds)
        ids = []
        for j,cmd in enumerate(cmds):
            if cmd is None:
                continue
            stats["nodes"]+=1
            nxt = snaps[j]
            if nxt["phase"]=="combat":
                enc.advance(parents[j],nxt)
                ids.append(j)
            else:
                check(nxt["phase"] in ("rewards","game_over","victory"),"branch exit")
                score[j] = float(nxt["phase"]!="game_over")
                stats["terminal_leaves"]+=1
        if not ids:
            break
        active = [snaps[j] for j in ids]
        if ply+1==DEPTH:
            _,values = main_policy(active)
            stats["value_leaves"]+=len(ids)
            score[ids] = values
            break
        cmds = [None]*size
        for j,q in zip(ids,main_policy(active)[0],strict=True):
            cmds[j] = dict(index=int(q.argmax()))
        parents = snaps
    check(np.isfinite(score).all(),"missing branch value")
    mean = score.reshape(-1,2).mean(0)
    winner = int(np.argmax(mean+.02*p[choices]))
    return choices[winner],score.tolist()

@torch.inference_mode()
def shard(k):
    path = Path(f"data/{k:04}.gz")
    if path.exists():
        return
    stats = Counter()
    pools = [[],[],[]]
    rng = random.Random(k)
    def audit(s):
        guard(s)
        stats["checked"] += 1
    audit.report = guard.report
    enc.guard = audit
    with ExitStack() as stack:
        games = [stack.enter_context(Combat()) for _ in range(4)]
        states = {i:e.run_reset(f"F9DSTA{k*4+i:06}") for i,e in enumerate(games)}
        steps = Counter()
        seen = Counter()
        keep = [[] for _ in games]
        for tick in range(2500):
            obs = [enc.encode(s) for s in states.values()]
            probs = model(collate(obs,CPU))[0].probs.tolist()
            for i,x,row in zip(list(states),obs,probs,strict=True):
                s = states[i]
                p = np.array(row[:len(legal_actions(s))],dtype=np.float32)
                a = int(p.argmax())
                if final(s):
                    b,score = look(games[i],s,p,steps[i],stats)
                    pools[int(a==b)].append((x,p,b,i,tick,score))
                    steps[i]+=1
                    if i%2:
                        a=b
                elif len(p)>1:
                    seen[i]+=1
                    item = (x,p,a,i,tick,None)
                    if len(keep[i])<24:
                        keep[i].append(item)
                    else:
                        j=rng.randrange(seen[i])
                        if j<24:
                            keep[i][j]=item
                nxt=advance(games[i],s,a)
                check(nxt["phase"] not in ("unsupported","stopped"),"bad transition")
                if nxt["phase"] in ("victory","game_over"):
                    del states[i]
                else:
                    states[i]=nxt
            if not states:
                break
        check(not states,"limit")
        pools[2]=sum(keep,[])
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as f:
        pickle.dump(pools,f,protocol=5)
    tmp.replace(path)
    print(k, list(map(len,pools)),dict(stats),"errors=0",flush=True)

if __name__=="__main__":
    print("collector",os.getpid(),flush=True)
    init(*f7.preflight())
    Path("data").mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(16) as pool:
        for _ in pool.imap_unordered(shard,range(1024)):
            pass
