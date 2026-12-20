"""Matched full-game forks at the final Boss. All raw data stays under target."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import json
import multiprocessing as mp

import torch
import numpy as np
from combat import Combat
from sts2_rl.terminal_10m import f7
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate
from sts2_rl.terminal_10m.env import legal_actions
from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy

OUT = Path("target/boss_switch")
WEIGHT = Path("target/compare363/target/terminal_10m_f8/tier-052.pt")
PACKAGE = Path("experiments/it09_combat_package")
CPU = torch.device("cpu")
ARMS = ("main","main_search","specialist","specialist_search")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":")))
    tmp.replace(path)


def init(engine, contract):
    global model, enc, specialist, guard
    torch.set_num_threads(1)
    guard = f7.configure(engine,OUT)
    enc = RunEncoder(f6=True,event_offers=True,guard=guard)
    p = torch.load(WEIGHT,map_location="cpu",weights_only=True)
    cfg = p["settings"]
    check((cfg["arm"],p["updates"],p["input_version"],cfg["input_version"],cfg["vocabulary_sha256"],
           cfg["multi_head_goals"],cfg["gamma"])==("F8",52,3,3,contract,[-101,-202,-102,-203,-1],.996),"F8 contract")
    model = RunTransformer(enc,num_value_heads=5)
    model.load_state_dict(p["model"],strict=True)
    model.eval()
    specialist = Stage2OnnxCombatPolicy(PACKAGE,conserve_potions=False)


def setup():
    engine, contract = f7.preflight()
    hashes = [sha256(p.read_bytes()).hexdigest() for p in (WEIGHT, PACKAGE/"model.onnx")]
    check(hashes==["15c20ca7618069e8c6da74adebbd57e7665857b8f4f339036c2fbc5c3e294599",
                   "7c9087139a7debea3e206f9c1b1c7cd1dd2d0b22a1f04b21fd45b66df1d699de"],"weights")
    init(engine,contract)
    config = dict(hashes=hashes,contract=contract,engine=sha256(Path(engine).read_bytes()).hexdigest())
    lock = OUT/"config.json"
    if lock.exists():
        check(json.loads(lock.read_text())==config,"runtime drift")
    else:
        save(lock,config)
    return engine,contract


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


@torch.inference_mode()
def collect(job):
    tag,offset = job
    dest = OUT/tag/f"batch-{offset:04}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    seeds = [f"{tag}{i:06}" for i in range(offset,offset+8)]
    records = [dict(seed=seed,actions=[],errors=0) for seed in seeds]
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in seeds]
        states = {i:e.run_reset(seed) for i,(e,seed) in enumerate(zip(engines,seeds))}
        for step in range(1,2501):
            probs,_ = main_policy(list(states.values()))
            for i,p in zip(list(states),probs,strict=True):
                s = states[i]
                row = records[i]
                if "entry" not in row and final(s):
                    c = s["combat"]
                    row.update(entry=digest(s),position=step-1,enemy=c["encounter"],
                               hp=c["player"]["hp"],potions=len(c["potions"]))
                a = int(p.argmax())
                row["actions"].append(a)
                nxt = advance(engines[i],s,a)
                phase = nxt["phase"]
                check(phase not in ("unsupported","stopped"),phase)
                if phase in ("victory","game_over") or step==2500:
                    row.update(end=phase if phase in ("victory","game_over") else "limit",checked=step)
                    del states[i]
                else:
                    states[i] = nxt
            if not states:
                break
    if tag=="QB1FULL":
        prior = json.loads(Path(f"target/compare363/additional/A-F8-052-{offset:04}.json").read_text())
        check({r["seed"]:(r["end"],r["checked"]) for r in records}==
              {r["seed"]:(r["end"],r["checked"]) for r in prior},"baseline mismatch")
    save(dest,records)
    return records


def run(evaluate):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("--tag",default="BOSSSW1")
    parser.add_argument("--n",type=int,default=8)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    (OUT/args.tag).mkdir(exist_ok=True)
    config = setup()
    start = perf_counter()
    if args.stage!="collect":
        return evaluate(args,config)
    check(args.n%8==0,"batch")
    stats = Counter()
    with mp.get_context("spawn").Pool(args.workers,initializer=init,initargs=config) as pool:
        for batch in pool.imap_unordered(collect,[(args.tag,i) for i in range(0,args.n,8)]):
            for r in batch:
                stats.update(checked=r["checked"],errors=r["errors"],runs=1)
                stats[r["end"]]+=1
                stats[r.get("enemy","early")]+=1
            print(round(perf_counter()-start,2),dict(stats),flush=True)
