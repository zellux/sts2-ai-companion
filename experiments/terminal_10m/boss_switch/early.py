"""Earlier boss openings are fight-only diagnostics. They do not change the final-boss study."""
import argparse
from time import perf_counter
import torch
import trial as t
from forks import play, PROTOCOL


@torch.inference_mode()
def sample(row):
    path = t.OUT/"early"/(row["seed"]+".json")
    if path.exists():
        return t.json.loads(path.read_text())
    found = []
    with t.Combat() as e:
        s = e.run_reset(row["seed"])
        prev = None
        for i,a in enumerate(row["actions"]):
            if s["act_index"]>=2:
                break
            if s["phase"]=="combat" and prev!="combat" and s["combat"]["room"]=="Boss":
                e.run_save("entry")
                c = s["combat"]
                r = dict(seed=row["seed"],enemy=c["encounter"],act=s["act_index"]+1,
                         prefix=i,hp=c["player"]["hp"],protocol=PROTOCOL,arms={})
                for arm in t.ARMS:
                    root = e.run_load("entry")
                    t.check(s==root,"early restore mismatch")
                    r["arms"][arm] = play(e,arm,root,False,local_only=True)
                e.run_load("entry")
                found.append(r)
            prev = s["phase"]
            t.enc.encode(s)
            s = t.advance(e,s,a)
    t.save(path,found)
    return found


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",type=int,default=128)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    config = t.setup()
    (t.OUT/"early").mkdir(exist_ok=True)
    rows = [r for i in range(0,args.n,8)
            for r in t.json.loads((t.OUT/"BOSSSW1"/f"batch-{i:04}.json").read_text())]
    count = 0
    start = perf_counter()
    with t.mp.get_context("spawn").Pool(args.workers,initializer=t.init,initargs=config) as pool:
        for i,results in enumerate(pool.imap_unordered(sample,rows),1):
            count += len(results)
            if i%8==0:
                print(i,count,round(perf_counter()-start,2),flush=True)
