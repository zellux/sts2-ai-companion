"""Score one observation per start or encounter, with paired bootstrap intervals."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path("target/boss_switch")
ARMS = ("main","main_search","specialist","specialist_search")
PAIRS = ((0,1),(0,2),(0,3),(2,3),(1,3))
N = 2000


def read(p):
    return json.loads(p.read_text())


def paired(a,b):
    d = np.asarray(b,dtype=int)-np.asarray(a,dtype=int)
    n = len(d)
    up,down = int(sum(d>0)),int(sum(d<0))
    # The paired difference takes three values. Multinomial draws exactly implement
    # nonparametric paired resampling with replacement from the n units.
    reps = np.random.default_rng(52809).multinomial(n,[up/n,down/n,1-(up+down)/n],size=50000)
    ci = np.quantile((reps[:,0]-reps[:,1])*100/n,[.025,.975])
    return dict(gained=up,lost=down,delta_pp=round(100*(up-down)/n,4),
                ci95_pp=list(map(lambda x:round(float(x),4),ci)))


def scores(rows):
    y = [[r["arms"][a]["win"] if r["arms"] else 0 for r in rows] for a in ARMS]
    wins = [sum(col) for col in y]
    contrasts = {ARMS[b]+"_vs_"+ARMS[a]:paired(y[a],y[b]) for a,b in PAIRS}
    patterns = Counter("".join(map(str,row)) for row in zip(*y,strict=True))
    return dict(n=len(rows),wins=wins,losses=[len(rows)-w for w in wins],
                pct=[round(w*100/len(rows),4) for w in wins],paired=contrasts,patterns=patterns)


def operational(rows):
    result = {}
    for a in ARMS:
        counts,sim,actions,forms = Counter(),Counter(),Counter(),Counter()
        latency = []
        seconds = 0
        for row in rows:
            r = row["arms"][a]
            counts.update(r["stats"])
            sim.update(r["simulation"])
            actions.update(r["actions"])
            if r["forms"]:
                forms.update(r["forms"])
            latency.extend(r["latency"])
            seconds += r["elapsed"]
            assert r["stats"]["decisions"]==len(r["trace"])==len(r["latency"])
            assert len(r["changes"])==r["stats"].get("overrides",0)
            assert r["end"]=="victory" if r["win"] and "act" not in row else True
        assert counts["branches"]==counts["terminal_leaves"]+counts["value_leaves"]
        assert counts["decisions"]==sum(actions.values())
        result[a] = dict(actual=counts,sim=sim,selected_actions=actions,forms=forms,
                         mean_ms=round(float(np.mean(latency)),3),
                         median_ms=round(float(np.median(latency)),3),
                         p95_ms=round(float(np.percentile(latency,95)),3),
                         worker_seconds=round(seconds,2),fights_per_worker_second=round(len(rows)/seconds,3),
                         decisions_per_worker_second=round(len(latency)/seconds,2))
    return result


def examples(rows):
    found = {}
    for r in rows:
        if r["enemy"]!="TEST_SUBJECT_BOSS":
            continue
        for a,b in (("main","main_search"),("specialist","specialist_search")):
            x,y = r["arms"][a],r["arms"][b]
            if x["win"]==y["win"] or not y["changes"]:
                continue
            key = b+("_gain" if y["win"] else "_loss")
            change = y["changes"][0]
            i = change["step"]
            if x["trace"][:i]!=y["trace"][:i] or i>=len(x["trace"]) or x["trace"][i]==y["trace"][i]:
                continue
            found.setdefault(key,dict(seed=r["seed"],hp=r["hp"],first_override=change,
                                      wins=[r["arms"][k]["win"] for k in ARMS]))
    return found


def main():
    tag = ROOT/"BOSSSW1"
    combined = [row for i in range(0,N,8) for row in read(tag/f"batch-{i:04}.json")]
    assert [r["seed"] for r in combined]==[f"BOSSSW1{i:06}" for i in range(N)]
    all_rows = [read(tag/"matched"/(r["seed"]+".json")) for r in combined]
    encounters = [r for r in all_rows if r["arms"]]
    audit = Counter()
    for r,c in zip(all_rows,combined,strict=True):
        assert r["seed"]==c["seed"] and not r["errors"] and not c["errors"]
        assert r["protocol"]==all_rows[0]["protocol"]
        assert c["end"] in ("victory","game_over","limit")
        if "entry" in c:
            assert r["entry"]==c["entry"] and r["baseline"]==c["end"]
            audit.update(read(ROOT/"audit"/(r["seed"]+".json")))
        else:
            assert c["end"]!="victory" and not r["arms"]
    assert audit["attempts"]==4*len(encounters)
    assert len(set(r["entry"] for r in encounters))==len(encounters)
    sm = [read(ROOT/"QB1FULL/smoke"/f"QB1FULL{i:06}.json") for i in range(8)]
    assert all(r["same_moves"] for r in sm if r["arms"])
    early = [r for i in range(128) for r in read(ROOT/"early"/f"BOSSSW1{i:06}.json")]
    data = dict(config=read(ROOT/"config.json"),arms=ARMS,protocol=all_rows[0]["protocol"],
                full=scores(all_rows),final=scores(encounters),operations=operational(encounters),
                verification=audit,smoke=operational([r for r in sm if r["arms"]]),
                prefix_outcomes=Counter(c["end"] for c in combined),
                collected_decisions=sum(c["checked"] for c in combined),
                baseline_outcome_diff=sum(not r["paired_baseline"] for r in encounters),
                baseline_action_diff=sum(not r["same_moves"] for r in encounters),
                examples=examples(encounters))
    data["by_enemy"] = {k:scores([r for r in encounters if r["enemy"]==k])
                        for k in sorted(set(r["enemy"] for r in encounters))}
    data["early"] = {i:scores([r for r in early if r["act"]==i]) for i in (1,2)}
    data["early_operations"] = operational(early)
    assert all(r["protocol"]==data["protocol"] for r in early)
    Path(__file__).with_name("results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    for title,x in [("full",data["full"]),("boss",data["final"]),*data["by_enemy"].items()]:
        print(title,x["n"],x["wins"],x["pct"],x["paired"]["specialist_search_vs_main"])


if __name__=="__main__":
    main()
