"""Fresh, search-free replays of recorded actions and diagnostics for the frozen ONNX adapter."""
from collections import Counter
import argparse
from time import perf_counter
import trial as t
from forks import compatible, pretty, PROTOCOL


def audit(row):
    path = t.OUT/"audit"/(row["seed"]+".json")
    if path.exists():
        return t.json.loads(path.read_text())
    result = t.json.loads((t.OUT/"BOSSSW1"/"matched"/(row["seed"]+".json")).read_text())
    t.check(result["protocol"]==PROTOCOL and row["end"]==result["baseline"],"wrong result")
    tally = Counter()
    if not result["arms"]:
        t.check(row["end"] in ("game_over","limit") and "entry" not in row,"ineligible")
        return {}
    with t.Combat() as e:
        s = e.run_reset(row["seed"])
        for idx in row["actions"][:row["position"]]:
            t.enc.encode(s)
            s = t.advance(e,s,idx)
        t.check(t.digest(s)==row["entry"]==result["entry"],"wrong opening")
        e.run_save("entry")
        for arm in t.ARMS:
            x = result["arms"][arm]
            state = e.run_load("entry")
            stats = Counter()
            changes = {d["step"]:d for d in x["changes"]}
            for i,idx in enumerate(x["trace"]):
                t.check(t.final(state),"routing")
                t.enc.encode(state)
                c = state["combat"]
                if i in changes:
                    t.check(pretty(state,idx)==changes[i]["moves"][1],"wrong override")
                if arm.startswith("specialist"):
                    reason = compatible(c,stats)
                    if reason:
                        stats["fallback"]+=1
                        if reason=="capacity":
                            p = t.specialist.protocol
                            for field in ("hand","enemies","actions","potions"):
                                if len(c[field])>getattr(p,"max_"+field):
                                    tally[arm+"_over_"+field]+=1
                    else:
                        for key in ("legacy_relic_cap","legacy_pile","legacy_power"):
                            if stats[key]>x["stats"].get(key,0):
                                raise ValueError("adapter count drift")
                state = t.advance(e,state,idx)
            t.check(state["phase"]==x["exit"] and state["hp"]==x["hp"],"fight outcome drift")
            t.check(stats["fallback"]==x["stats"].get("fallback",0),"fallback count")
            for idx in x["tail"]:
                t.check(not t.final(state),"tail")
                t.enc.encode(state)
                state = t.advance(e,state,idx)
            t.check(state["phase"]==x["end"],"terminal drift")
            tally["attempts"]+=1
            tally["steps"]+=len(x["trace"])+len(x["tail"])
    t.save(path,tally)
    return tally


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--n",type=int,default=2000)
    args = parser.parse_args()
    config = t.setup()
    (t.OUT/"audit").mkdir(exist_ok=True)
    rows = [r for i in range(0,args.n,8)
            for r in t.json.loads((t.OUT/"BOSSSW1"/f"batch-{i:04}.json").read_text())]
    stats = Counter()
    start = perf_counter()
    with t.mp.get_context("spawn").Pool(args.workers,initializer=t.init,initargs=config) as pool:
        for i,x in enumerate(pool.imap_unordered(audit,rows),1):
            stats.update(x)
            if i%100==0 or i==args.n:
                print(i,round(perf_counter()-start,2),dict(stats),flush=True)
