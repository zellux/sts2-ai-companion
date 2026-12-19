"""Run Benchmark V1 with the isolated v3 runtime. See the comparison report."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path

import torch
import combat
from sts2_rl.terminal_10m import checkpoint, f7
from sts2_rl.terminal_10m.env import legal_actions
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate

BASE = Path("target/benchmark_v1")
RT = Path("target/compare363")
OUT = RT/"scores"
WEIGHTS = {
    "F7-363": (RT/"target/terminal_10m_f7/tier-363.pt", "8c29294c1df709e56d13f5cb5dce5cd9e1618235a3aff30f6916bde3a04cb245"),
    "F6-210": (RT/"target/terminal_10m_f6/tier-210.pt", "48ddaae16a7431a8aea138aea641716d36bf2fdb54d308a8e4f37836a370e75e"),
    "F6-087": (Path("target/v3weights/tier-087.pt"), "9ebb7b06b0259941f591272fd7ff258c1037d64d12b55b136c5d637a08bcb6d9"),
}
ADDITIONAL = {
    "F7-180": (RT/"target/terminal_10m_f7/tier-180.pt", "3f61041b02e589ec063316080b4bc194d6f4606c1f1adaf5a4b26a0217b195b6"),
    "F8-020": (RT/"target/terminal_10m_f8/tier-020.pt", "5610a36a489f6610d6b23368f80fa614add778faee2031da94780ebba5666054"),
    "F8-052": (RT/"target/terminal_10m_f8/tier-052.pt", "15c20ca7618069e8c6da74adebbd57e7665857b8f4f339036c2fbc5c3e294599"),
}
if os.getenv("BENCH_COHORT")=="2":
    OUT = RT/"additional"
    WEIGHTS = ADDITIONAL
CPU = torch.device("cpu")
MODELS = {}


def read(name):
    return json.loads((BASE/name).read_text())


def rows(name):
    with gzip.open(BASE/(name+".jsonl.gz"),"rt") as f:
        yield from map(json.loads,f)


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)


def preflight():
    OUT.mkdir(parents=True, exist_ok=True)
    engine, digest = f7.preflight()
    for name, expected in read("manifest.json")["uncompressed_sha256"].items():
        path = BASE/name
        raw = gzip.open(path,"rb").read() if name.endswith(".gz") else path.read_bytes()
        if sha256(raw).hexdigest()!=expected:
            raise ValueError(name)
    for path, expected in WEIGHTS.values():
        if sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(path)
    config = dict(bridge=sha256(Path(engine).read_bytes()).hexdigest(), protocol=digest,
                  models={k:v[1] for k,v in WEIGHTS.items()})
    if (OUT/"config.json").exists() and json.loads((OUT/"config.json").read_text())!=config:
        raise ValueError("incompatible evaluation cache")
    save(OUT/"config.json",config)
    return engine,digest


def init(engine,digest,strict=True):
    torch.set_num_threads(1)
    guard = f7.configure(engine,OUT)
    for key,(path,_) in WEIGHTS.items():
        payload = torch.load(path,map_location="cpu",weights_only=True)
        cfg = payload["settings"]
        arm, tier = key.split("-")
        v3 = arm in ("F7","F8")
        if (cfg["arm"]!=arm or payload["updates"]!=int(tier) or payload["format_version"]!=1
                or cfg["gamma"]!=0.996 or cfg["multi_head_goals"]!=[-101,-202,-102,-203,-1]
                or payload.get("input_version",1)!=(3 if v3 else 1)
                or (v3 and (cfg["input_version"]!=3 or cfg["vocabulary_sha256"]!=digest))):
            raise ValueError(key)
        enc = RunEncoder(f6=True,event_offers=v3,guard=guard if strict else None)
        model = RunTransformer(enc,num_value_heads=5)
        params = payload["model"]
        if not v3:
            checkpoint.migrate_inputs(model,params)
        model.load_state_dict(params,strict=True)
        MODELS[key] = model.eval(),enc


def predict(key, states):
    model, enc = MODELS[key]
    dist,v = model(collate([enc.encode(s) for s in states],CPU))
    if not torch.isfinite(v).all():
        raise ValueError("nonfinite prediction")
    return dist.probs.argmax(1).tolist(),v.tolist(),dist.probs.tolist()


@torch.inference_mode()
def games(job):
    key,offset,seeds = job
    path = OUT/f"A-{key}-{offset:04d}.json"
    if path.exists():
        return json.loads(path.read_text())
    results = []
    enc = MODELS[key][1]
    with ExitStack() as stack:
        engines = [stack.enter_context(combat.Combat()) for _ in seeds]
        states = {i:e.run_reset(seed) for i,(seed,e) in enumerate(zip(seeds,engines))}
        bosses = [set() for _ in seeds]
        for step in range(1,2501):
            indices = list(states)
            moves,_,_ = predict(key,states.values())
            for i,move in zip(indices,moves,strict=True):
                s = states[i]
                if s["phase"]=="combat" and s["combat"]["room"]=="Boss":
                    bosses[i].add(s["act_index"]+1)
                nxt = engines[i].run_step(move)
                enc.advance(s,nxt)
                phase = nxt["phase"]
                if phase in ("victory","game_over") or step==2500:
                    results.append(dict(seed=seeds[i],end=phase if phase in ("victory","game_over") else "limit",
                                        passed=3 if phase=="victory" else nxt["act_index"],
                                        floor=nxt["total_floor"],boss=sorted(bosses[i]),checked=step,errors=0))
                    del states[i]
                else:
                    states[i] = nxt
            if not states:
                break
    save(path,results)
    return results


def run(panel,workers):
    config = preflight()
    if panel=="A":
        seeds = read("full.json")
        jobs = [(key,i,seeds[i:i+8]) for i in range(0,len(seeds),8) for key in WEIGHTS]
        task = games
    else:
        return other(panel,workers,config)
    collect(task,jobs,workers,config)


def collect(task,jobs,workers,config):
    init(*config)
    total = Counter()
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=config) as pool:
        for i,batch in enumerate(pool.imap_unordered(task,jobs),1):
            total.update(checked=sum(r["checked"] for r in batch),errors=sum(r["errors"] for r in batch),
                         rows=len(batch))
            if i%20==0 or i==len(jobs):
                print(i,len(jobs),dict(total),flush=True)


def restore(s):
    if "_card_instances" in s:
        s["_card_instances"] = {int(i):v for i,v in s["_card_instances"].items()}
    return s


def synthetic(config):
    from sts2_rl.terminal_10m import mechanics_benchmark as mb, v1_tactical as tactical
    init(*config,strict=False)
    combat.ENGINE = Path("target/bench-tactical/release/combat-bridge").resolve()
    if sha256(combat.ENGINE.read_bytes()).hexdigest()!=read("manifest.json")["tactical_engine"]:
        raise ValueError("tactical bridge")
    cases = []
    for row in rows("B"):
        for k in ("a","b"):
            restore(row[k]["state"])
            row[k] = mb.Decision(**row[k])
        cases.append(mb.Case(**row))
    for key,(model,enc) in MODELS.items():
        result = mb.evaluate(model,enc,cases)
        save(OUT/f"B-{key}.json",result)
        print(key,"mechanics",sum(r["n"] for r in result.values()),flush=True)
    puzzles = list(rows("C"))
    grades = defaultdict(dict)
    for start in range(0,len(puzzles),20):
        batch = puzzles[start:start+20]
        nodes = tactical.panel(batch)
        for key,(model,enc) in MODELS.items():
            grades[key].update(tactical.evaluate(model,enc,nodes,cases=batch)["rows"])
        if start%200==0:
            print(start,flush=True)
    for key,data in grades.items():
        save(OUT/f"C-{key}.json",data)
        print(key,len(data),sum(v["miss"] is None for v in data.values()))


def other(panel,workers,config):
    if panel=="BC":
        return synthetic(config)
    replay(panel,workers,config)


def legacy(s):
    # Compare everything except the regenerated preview and new visible event fields.
    if s["phase"]=="combat":
        return dict(s,combat=dict(s["combat"],actions=[
            {k:v for k,v in a.items() if k!="preview"} for a in legal_actions(s)]))
    return dict(s,actions=[{k:v for k,v in a.items() if k!="offer"} for a in legal_actions(s)])


def fight(e, key, root):
    s = e.run_load("fight")
    if s!=root:
        raise ValueError("fight restore")
    for step in range(1,1001):
        moves,_,_ = predict(key,[s])
        nxt = e.run_step(moves[0])
        MODELS[key][1].advance(s,nxt)
        if nxt["phase"]!="combat":
            if nxt["phase"] in ("unsupported","stopped"):
                raise ValueError(nxt["phase"])
            hp = max(0,nxt["hp"])
            return dict(win=int(nxt["phase"]!="game_over"),hp=hp,
                        cost=root["hp"]-hp,steps=step,end=nxt["phase"])
        s = nxt
    raise ValueError("fight step limit")


@torch.inference_mode()
def replay_seed(job):
    seed, prefix, cases = job
    path = OUT/f"roots-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    result = []
    enc = MODELS[next(iter(WEIGHTS))][1]
    with combat.Combat() as e:
        s = e.run_reset(seed)
        pos = 0
        for row in sorted(cases,key=lambda r:r["step"]):
            count = 0
            while pos<row["step"]:
                enc.encode(s)
                count += 1
                nxt = e.run_step(prefix[pos])
                enc.advance(s,nxt)
                pos += 1
                s = nxt
            root = s
            if row["extra"]:
                e.run_save("restore")
                for idx in row["extra"]:
                    enc.encode(root)
                    count += 1
                    root = e.run_step(idx)
            expected = restore(row["state"])
            if legacy(root)!=legacy(expected):
                raise ValueError((seed,pos,"state mismatch",[k for k in root if root[k]!=expected.get(k)]))
            data = {}
            if row["panel"]=="D":
                e.run_save("fight")
                for key in MODELS:
                    data[key] = fight(e,key,root)
                    count += data[key]["steps"]
                e.run_load("fight")
            else:
                for key in MODELS:
                    moves,v,p = predict(key,[root])
                    count += 1
                    data[key] = dict(move=moves[0],v=v[0],p=p[0])
            if row["extra"] and e.run_load("restore")!=s:
                raise ValueError("failed to restore")
            result.append(dict(seed=seed,panel=row["panel"],kind=row["kind"],key=row["fingerprint"],
                               refreshed=root!=expected,data=data,checked=count,errors=0))
    save(path,result)
    return result


def replay(panel,workers,config):
    if panel!="DEF":
        raise ValueError(panel)
    prefixes = {r["seed"]:r["actions"] for r in rows("prefixes")}
    grouped = defaultdict(list)
    for name in "EFD":
        for r in rows(name):
            grouped[r["seed"]].append(r)
    collect(replay_seed,[(s,prefixes[s],cases) for s,cases in grouped.items()],workers,config)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel")
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    run(args.panel,args.workers)
