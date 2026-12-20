"""A fixed-compute information-set search, restricted to the current fight."""
from collections import Counter
from time import perf_counter
import numpy as np
import torch
import trial as t
from trial import check, Combat, legal_actions, final, advance, digest

WORLDS, DEPTH = 4, 8
PROTOCOL = dict(worlds=WORLDS,depth=DEPTH,top=2,gate=.9,prior=.02,min_prior=.0001)
TYPES = {"play","end","potion","choose_pick","choose_done"}


def compatible(c,stats):
    p = t.specialist.protocol
    if len(c["relics"])>p.max_relics:
        stats["legacy_relic_cap"]+=1
    if any(k not in p.power_to_idx for x in [c["player"],*c["enemies"]] for k,_ in x["powers"]):
        stats["legacy_power"]+=1
    if any(k not in p.card_to_idx for pile in ("draw_pile","discard_pile","exhaust_pile") for k in c[pile]):
        stats["legacy_pile"]+=1
    if not t.specialist._can_encode(c) or len(c["potions"])>p.max_potions:
        return "capacity"
    if any(h["kind"] not in p.card_to_idx for h in c["hand"]):
        return "hand"
    if any(x["kind"] not in p.potion_to_idx for x in c["potions"]):
        return "potion_id"
    for a in c["actions"]:
        if a["type"] not in TYPES:
            return "action"
        if a["type"]=="choose_pick" and a["card"]["kind"] not in p.card_to_idx:
            return "pick"
        if a["type"]=="potion" and a["potion_kind"] not in p.potion_to_idx:
            return "potion_id"
    return None


def policy(states, specialist, stats):
    stats["decisions"]+=len(states)
    if not specialist:
        return t.main_policy(states)[0]
    out = [None]*len(states)
    ok, fallback = [], []
    for i,s in enumerate(states):
        t.guard(s)
        why = compatible(s["combat"],stats)
        if why:
            fallback.append(i)
            stats["fallback_"+why]+=1
            stats["fallback"]+=1
        else:
            ok.append(i)
    if ok:
        _,probs,_ = t.specialist.infer_batch([states[i]["combat"] for i in ok])
        for i,p in zip(ok,probs,strict=True):
            out[i] = p[:len(legal_actions(states[i]))]
            check(abs(float(out[i].sum())-1)<.0001,"specialist mask")
    if fallback:
        pp,_ = t.main_policy([states[i] for i in fallback])
        for i,p in zip(fallback,pp,strict=True):
            out[i] = p
    return out


def pretty(s,i):
    c = s["combat"]
    a = c["actions"][i]
    what = a["type"]
    if what=="play":
        what = c["hand"][a["slot"]]["kind"]
    elif what=="choose_pick":
        what += ":"+a["card"]["kind"]
    elif what=="potion":
        what += ":"+a["potion_kind"]
    if a.get("target") is not None:
        what += "@"+str(a["target"])
    return what


def look(e,s,p,step,special,stats,simulation):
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
                t.enc.advance(parents[j],nxt)
                ids.append(j)
            else:
                check(nxt["phase"] in ("rewards","game_over","victory"),"branch exit")
                score[j] = float(nxt["phase"]!="game_over")
                stats["terminal_leaves"]+=1
        if not ids:
            break
        active = [snaps[j] for j in ids]
        if ply+1==DEPTH:
            # The specialist's native critic has a different reward scale.
            _,values = t.main_policy(active)
            stats["value_leaves"]+=len(ids)
            score[ids] = values
            break
        cmds = [None]*size
        for j,q in zip(ids,policy(active,special,simulation),strict=True):
            cmds[j] = dict(index=int(q.argmax()))
        parents = snaps
    check(np.isfinite(score).all(),"missing branch value")
    mean = score.reshape(-1,2).mean(0)
    winner = int(np.argmax(mean+.02*p[choices]))
    if winner:
        stats["overrides"]+=1
        return choices[1],dict(step=step,turn=s["combat"]["round"],
                               moves=[pretty(s,i) for i in choices],priors=p[choices].tolist(),
                               mean=mean.tolist())
    return best,None


def play(e,arm,s,probe,local_only=False):
    spec = arm.startswith("specialist")
    search = arm.endswith("search")
    stats, simulation, actions = Counter(),Counter(),Counter()
    trace, latency, changes, forms = [],[],[],set()
    phase_marks = []
    start = perf_counter()
    for step in range(1000):
        if s["phase"]!="combat":
            break
        check(s["combat"]["room"]=="Boss" and (local_only or final(s)),"routing")
        c = s["combat"]
        if c["encounter"]=="TEST_SUBJECT_BOSS":
            forms.update(x["max_hp"] for x in c["enemies"] if x["monster_id"]=="TEST_SUBJECT")
        ts = perf_counter()
        p, = policy([s],spec,stats)
        a,detail = look(e,s,p,step,spec,stats,simulation) if search else (int(p.argmax()),None)
        latency.append(round(1000*(perf_counter()-ts),4))
        if detail:
            changes.append(detail)
        act = legal_actions(s)[a]
        actions[act["type"]]+=1
        if act.get("target") is not None:
            stats["targeted"]+=1
        trace.append(a)
        s = advance(e,s,a)
        if probe:
            phase_marks.append(digest(s))
    check(s["phase"] in ("game_over","rewards","victory"),"combat timeout or unsupported exit")
    elapsed = perf_counter()-start
    combat_end, hp = s["phase"],s["hp"]
    tail = []
    for _ in range(0 if local_only else 128):
        if s["phase"] in ("game_over","victory"):
            break
        check(not final(s),"unexpected reentry")
        q, = t.main_policy([s])[0]
        a = int(q.argmax())
        tail.append(a)
        s = advance(e,s,a)
    check(local_only or s["phase"] in ("game_over","victory"),"post combat timeout")
    return dict(win=int(s["phase"]!="game_over"),end=s["phase"],exit=combat_end,hp=hp,
                stats=stats,simulation=simulation,trace=trace,tail=tail,forms=sorted(forms),
                changes=changes,actions=actions,latency=latency,elapsed=elapsed,marks=phase_marks)


@torch.inference_mode()
def match(job):
    row,dest,probe = job
    file = dest/(row["seed"]+".json")
    if file.exists():
        return t.json.loads(file.read_text())
    result = dict(seed=row["seed"],errors=0,baseline=row["end"],arms={},protocol=PROTOCOL)
    if "entry" not in row:
        check(row["end"]!="victory","missed boss")
        t.save(file,result)
        return result
    result.update(enemy=row["enemy"],hp=row["hp"],prefix=row["position"],entry=row["entry"])
    with Combat() as e:
        s = e.run_reset(row["seed"])
        for a in row["actions"][:row["position"]]:
            t.enc.encode(s)
            s = advance(e,s,a)
        check(final(s) and digest(s)==row["entry"],"entry mismatch")
        e.run_save("entry")
        for arm in t.ARMS:
            root = e.run_load("entry")
            check(root==s,"changed original")
            data = play(e,arm,root,probe)
            result["arms"][arm] = data
            if probe:
                state = e.run_load("entry")
                for idx,expected in zip(data["trace"],data["marks"],strict=True):
                    state = advance(e,state,idx)
                    check(digest(state)==expected,"search polluted transition")
            del data["marks"]
        base = result["arms"]["main"]
        result["paired_baseline"] = (row["end"]==base["end"])
        result["same_moves"] = (row["actions"][row["position"]:]==base["trace"]+base["tail"])
    t.save(file,result)
    return result


def evaluate(args,config):
    dest = t.OUT/args.tag/args.stage
    dest.mkdir(exist_ok=True)
    rows = [r for i in range(0,args.n,8)
            for r in t.json.loads((t.OUT/args.tag/f"batch-{i:04}.json").read_text())]
    jobs = [(r,dest,args.stage=="smoke") for r in rows]
    start = perf_counter()
    stats = Counter()
    with t.mp.get_context("spawn").Pool(args.workers,initializer=t.init,initargs=config) as pool:
        for i,r in enumerate(pool.imap_unordered(match,jobs),1):
            check(r["protocol"]==PROTOCOL,"configuration drift")
            stats.update(n=1,errors=r["errors"])
            for k,data in r["arms"].items():
                stats[k]+=data["win"]
                stats["checked"]+=data["stats"]["decisions"]+data["simulation"].get("decisions",0)+data["stats"].get("value_leaves",0)
            if i%16==0 or args.stage=="smoke" or i==len(rows):
                print(i,round(perf_counter()-start,2),dict(stats),flush=True)
