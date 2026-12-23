"""A0 paired route probe. Use PYTHONPATH=python from the project root."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import torch
import evaluate as ev
from evaluate import combat, f7, ancient_inputs, check, PARENT, collate, CPU

OUT = Path("target/f11_route")


def init(engine, weights):
    global models
    ev.ROOT = OUT
    models = []
    for w in weights:
        ev.init(engine,w)
        models.append(ev.model)


def distance(a):
    if a.get("point_type") == "Elite":
        return 0
    return a.get("lookahead",{}).get("dist_elite",9)


@torch.inference_mode()
def play(job):
    arm, offset = job
    rows = [Counter() for _ in range(16)]
    with ExitStack() as stack:
        envs = [stack.enter_context(combat.Combat()) for _ in rows]
        states = {i:e.run_reset(f"F11FIX{offset+i:06}",ascension=0,swap_potions=True)
                  for i,e in enumerate(envs)}
        for step in range(2500):
            if not states:
                break
            for s in states.values():
                check(s,0)
            obs = [ev.encoder.encode(s) for s in states.values()]
            batch = collate(obs,CPU)
            pi,v = models[min(arm,1)](batch)
            assert torch.isfinite(pi.probs).all() and torch.isfinite(v).all()
            acts = pi.logits.argmax(-1).tolist()
            forks = [j for j,s in enumerate(states.values()) if s["phase"]=="map"
                     and len(set(map(distance,s["actions"])))>1]
            if forks:
                q,u = models[int(arm==0)](collate([obs[j] for j in forks],CPU))
                assert torch.isfinite(q.probs).all() and torch.isfinite(u).all()
                other = dict(zip(forks,q.logits.argmax(-1).tolist(),strict=True))
            for j,i in enumerate(list(states)):
                s,r,a = states[i],rows[i],acts[j]
                r["checked"] += 1
                if j in forks:
                    old,new = (a,other[j]) if arm==0 else (other[j],a)
                    ds = list(map(distance,s["actions"]))
                    r["forks"] += 1
                    r["closer"] += int(ds[new]<ds[old])
                    r["farther"] += int(ds[new]>ds[old])
                    if min(ds)==0:
                        r["direct"] += 1
                        r["old"] += int(ds[old]==0)
                        r["new"] += int(ds[new]==0)
                        r["add"] += int(ds[new]==0<ds[old])
                        r["drop"] += int(ds[old]==0<ds[new])
                    if arm==2 and ds[old]!=ds[new]:
                        a = old
                        r["swaps"] += 1
                t = envs[i].run_step(a)
                assert t["phase"] not in ("unsupported","stopped")
                check(t,0)
                ev.encoder.advance(s,t,a)
                if t["phase"]=="combat" and s["phase"]!="combat" and t["combat"]["room"]=="Elite":
                    r["elite"] += 1
                    r["first"] += int(t["act_index"]==0)
                if t["phase"] in ("victory","game_over"):
                    r["win"] = int(t["phase"]=="victory")
                    del states[i]
                else:
                    states[i]=t
        assert not states
    path = OUT/f"arm{arm}-{offset}.json"
    path.write_text(json.dumps(rows))
    return job, sum(rows,Counter())


if __name__ == "__main__":
    assert __debug__
    ev.ROOT = OUT
    engine,digest = f7.preflight()
    weights = []
    for r,path,h in [(0,Path("target/f11_eval/0.pt"),json.loads(Path("target/f11_eval/eval-0.json").read_text())["sha"]),
                     (35,OUT/"35.pt","155fb350fa412ac9f7311be08acbe389068ed6555619b1ecb5fa872c6d86598e")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h
        ck = torch.load(path,map_location="cpu",weights_only=True)
        cfg=ck["settings"]
        assert ck["updates"]==r and cfg["experiment"]=="F11" and cfg["initial_sha256"]==PARENT
        assert cfg["visible_schema"]==ancient_inputs.schema(False) and cfg["vocabulary_sha256"]==digest
        assert ck["input_version"]==cfg["input_version"]==7
        assert cfg["ascension_schema"]==hashlib.sha256(Path(__file__).with_name("ascension.py").read_bytes()).hexdigest()
        weights.append(ck["model"])
    with ProcessPoolExecutor(6,mp_context=ev.mp.get_context("spawn"),initializer=init,initargs=(engine,weights)) as pool:
        for job,counts in pool.map(play,[(a,i) for i in range(0,128,16) for a in range(3)]):
            print(job,counts,flush=True)
