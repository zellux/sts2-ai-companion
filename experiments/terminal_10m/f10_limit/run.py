"""Run with PYTHONPATH=python from the repository root. Resume by rerunning."""
import hashlib
import json
import multiprocessing as mp
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
import combat
from sts2_rl.terminal_10m import f7, ancient_inputs
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate
from sts2_rl.terminal_10m.env import legal_actions
from report import summarize

OUT = Path("target/f10_limit")
CK = Path("target/eval_gamma1_r1200/boost.pt")
CPU = torch.device("cpu")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def init(engine, weights):
    global model, enc
    torch.set_num_threads(1)
    enc = RunEncoder(f6=True, event_offers=True, v5=True, guard=f7.configure(engine, OUT))
    model = RunTransformer(enc, num_value_heads=5)
    model.load_state_dict(weights)
    model.eval()


def infer(states):
    global checked
    for s in states:
        assert s["ascension"] == level
    pi, v = model(collate([enc.encode(s) for s in states], CPU))
    checked += len(states)
    assert torch.isfinite(pi.probs).all() and torch.isfinite(v).all()
    return pi, v


def public(state):
    # Python keeps visible history alongside the simulator fields.
    if isinstance(state, dict):
        return {k:public(v) for k,v in state.items() if not k.startswith("_")}
    if isinstance(state, list):
        return [public(v) for v in state]
    return state


def boss(s):
    return s["phase"] == "combat" and s["act_index"] == 2 and s["combat"]["room"] == "Boss"


def look(env, s, choices, probs, step):
    # Same random world for both moves, independent of the real run seed.
    env.run_save("look")
    assert env.runs_fork("look", 8)["n"] == 8
    cmds = [dict(index=choices[j%2], combat_seed=710009+101*step+j//2) for j in range(8)]
    parents = [s]*8
    scores = [None]*8
    for depth in range(8):
        nxt = env.runs_step(cmds)
        live = []
        for j, cmd in enumerate(cmds):
            if cmd is None:
                continue
            t = nxt[j]
            assert t["ascension"] == level
            if boss(t) and t["combat"]["encounter"] == s["combat"]["encounter"]:
                enc.advance(parents[j], t, cmd["index"])
                live.append(j)
            else:
                assert t["phase"] in ("game_over", "victory", "rewards") or boss(t), t["phase"]
                scores[j] = float(t["phase"] != "game_over")
        if not live:
            break
        pi, v = infer([nxt[j] for j in live])
        cmds = [None]*8
        for j, a, value in zip(live, pi.logits.argmax(-1).tolist(), v.tolist(), strict=True):
            cmds[j] = dict(index=a)
            if depth == 7:
                scores[j] = value
        parents = nxt
    return max(choices, key=lambda a: sum(scores[choices.index(a)::2])/4 + .02*probs[a])


@torch.inference_mode()
def play(job):
    global checked, level
    level, start = job
    checked = 0
    path = OUT / f"a{level}-{start:04}.json"
    if path.exists():
        return json.loads(path.read_text())
    seeds = [f"X43ASC{i:06}" for i in range(start, min(start+16, 1000))]
    with ExitStack() as ctx:
        envs = [ctx.enter_context(combat.Combat()) for _ in seeds]
        states = {i:e.run_reset(sd, ascension=level, swap_potions=True) for i,(e,sd) in enumerate(zip(envs,seeds))}
        roots = {}
        rows = [dict(seed=sd, searches=0, overrides=0) for sd in seeds]
        for arm in ("greedy", "search"):
            if arm == "search":
                states = {}
                for i,(state,_) in roots.items():
                    restored = envs[i].run_load("entry")
                    assert public(state) == restored
                    states[i] = state
                for i,row in enumerate(rows):
                    if i not in roots:
                        row[arm] = row["greedy"]
            fights = [[] for _ in seeds]
            steps = [roots[i][1] if arm=="search" and i in roots else 0 for i in range(len(seeds))]
            turns = [0]*len(seeds)
            while states:
                pi, _ = infer(list(states.values()))
                for i,a,p in zip(list(states),pi.logits.argmax(-1).tolist(),pi.probs.tolist(),strict=True):
                    e,s,r = envs[i],states[i],rows[i]
                    if boss(s):
                        if i not in roots:
                            e.run_save("entry")
                            roots[i] = s,steps[i]
                        name = s["combat"]["encounter"]
                        if not fights[i] or fights[i][-1] != name:
                            fights[i].append(name)
                            turns[i] = 0
                        if arm == "search" and p[a] < .9:
                            order = sorted(range(len(legal_actions(s))),key=p.__getitem__,reverse=True)
                            if len(order)>1 and p[order[1]]>1e-4:
                                b = look(e,s,order[:2],p,turns[i])
                                r["searches"] += 1
                                r["overrides"] += int(a != b)
                                a = b
                        turns[i] += 1
                    t = e.run_step(a)
                    enc.advance(s,t,a)
                    steps[i] += 1
                    assert t["ascension"] == level and t["phase"] not in ("unsupported","stopped")
                    if t["phase"] in ("victory","game_over") or steps[i] == 2500:
                        win = int(t["phase"] == "victory")
                        assert not win or len(fights[i]) == 1 + (level == 10)
                        r[arm] = dict(win=win, bosses=fights[i], steps=steps[i],
                                      trunc=t["phase"] not in ("victory","game_over"))
                        del states[i]
                    else:
                        states[i] = t
    result = dict(level=level, start=start, checked=checked, errors=0, rows=rows)
    save(path,result)
    return result


if __name__ == "__main__":
    assert __debug__
    OUT.mkdir(exist_ok=True)
    engine, digest = f7.preflight()
    ck = torch.load(CK,map_location="cpu",weights_only=True)
    cfg = ck["settings"]
    assert sha(CK) == "70709b0fe8480b22c4e4513e1088fecc6b920c18f210fa7ea0fa52a506d616d8"
    assert ck["updates"] == 1200 and cfg["gamma"] == 1 and cfg["vocabulary_sha256"] == digest
    assert cfg["visible_schema"] == ancient_inputs.schema(False) and ck["input_version"] == cfg["input_version"] == 5
    lock = dict(engine=sha(Path(engine)), weights=sha(CK), code=sha(Path(__file__)), vocabulary=digest)
    manifest = OUT/"manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == lock
    else:
        shutil.copy2(engine,OUT/"bridge")
        save(manifest,lock)
    assert sha(OUT/"bridge") == lock["engine"]
    jobs = [(a,i) for i in range(0,1000,16) for a in [10,0,9,1,8,2,7,3,6,4,5]]
    batches = []
    with ProcessPoolExecutor(10,mp_context=mp.get_context("spawn"),initializer=init,
                             initargs=(OUT/"bridge",ck["model"])) as pool:
        for batch in pool.map(play,jobs):
            batches.append(batch)
            print(time.ctime(),len(batches),batch["level"],batch["checked"],flush=True)
            if len(batches)%11 == 0:
                save(OUT/"summary.json",summarize(batches))
