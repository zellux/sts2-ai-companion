"""Aggregate the two V1 runs with source-seed paired uncertainty."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

RT = Path("target/compare363")
BASE = Path("target/benchmark_v1")
REPORT = Path("experiments/terminal_10m/benchmark_v1")
MODELS = ["F6-087","F6-210","F7-180","F7-363","F8-020","F8-052"]
PAIRS = [(0,1),(1,2),(2,3),(1,3),(3,4),(4,5),(3,5),(1,5),(0,5)]


def read(path):
    return json.loads(path.read_text())


def rows(name):
    with gzip.open(BASE/(name+".jsonl.gz"),"rt") as f:
        yield from map(json.loads,f)


def check(condition, label):
    if not condition:
        raise ValueError(label)


def paired(values, seeds):
    """Difference of means. Resample whole source runs, including all their roots."""
    values = np.asarray(values,dtype=float)
    check(len(values)==len(seeds) and np.isfinite(values).all(),"finite and paired")
    _,ids = np.unique(seeds,return_inverse=True)
    counts = np.bincount(ids)
    totals = np.zeros((len(counts),values.shape[1]))
    np.add.at(totals,ids,values)
    rng = np.random.default_rng(36352)
    parts = []
    for _ in range(50):
        chosen = rng.integers(len(counts),size=(100,len(counts)))
        parts.append(totals[chosen].sum(axis=1)/counts[chosen].sum(axis=1)[:,None])
    trials = np.concatenate(parts)
    result = {}
    for a,b in PAIRS:
        diff = values[:,b]-values[:,a]
        result[MODELS[b]+" vs "+MODELS[a]] = dict(
            delta=float(diff.mean()),ci95=np.quantile(trials[:,b]-trials[:,a],[.025,.975]).tolist(),
            higher=int((diff>0).sum()),lower=int((diff<0).sum()))
    return result


def mechanics(records):
    scores = Counter()
    totals = Counter()
    for x in records.values():
        metric = x["metric"]
        totals[metric] += x["n"]
        if metric!="preference":
            stat = {"sequence":"greedy_complete","flip":"greedy_flip"}.get(metric,"paired_pass")
            scores[metric] += round(x["n"]*x[stat])
    check(sum(totals.values())==580 and totals["preference"]==402,"mechanics")
    return dict(correct=sum(scores.values()),success=scores,totals=totals,
                preference_delta={k:r["delta"] for k,r in records.items() if r["metric"]=="preference"})


def project_root(r, data, ans):
    if r["panel"]=="D":
        check(data["end"] in ("game_over","rewards","victory"),data["end"])
        return dict(survived=data["win"],hp_cost=data["cost"])
    if r["panel"]=="E":
        i,j = ans["moves"]
        choose_first = data["p"][i]>=data["p"][j]
        y = ans["outcomes"][0::2] if choose_first else ans["outcomes"][1::2]
        return dict(act_clear=sum(y)/len(y),free_choice_in_pair=int(data["move"] in (i,j)),
                    exact_tie=int(data["p"][i]==data["p"][j]))
    v = data["v"]
    # The fifth head is trained on discounted victory with reward on the last action.
    targets = [y*.996**(stop[2]-1) for y,stop in zip(ans["outcomes"],ans["stops"],strict=True)]
    target = sum(targets)/len(targets)
    return dict(mse=(v-target)**2,forecast=v,reference=target,
                raw_win_rate=ans["rate"],raw_rate_mse=(v-ans["rate"])**2)


def aggregate(records):
    return {k:float(np.mean([r[k] for r in records])) for k in records[0]}


def main():
    config = {}
    dirs = {}
    roots = {}
    checks = Counter()
    for d in [RT/"scores",RT/"additional"]:
        cfg = read(d/"config.json")
        if config:
            check(cfg["bridge"]==config["bridge"] and cfg["protocol"]==config["protocol"],"runtime")
        config.update(bridge=cfg["bridge"],protocol=cfg["protocol"],
                      models={**config.get("models",{}),**cfg["models"]})
        table = {}
        for path in d.glob("roots-*.json"):
            for r in read(path):
                check(not r["errors"] and r["key"] not in table,"duplicate or invalid")
                checks["replay_and_inference"]+=r["checked"]
                table[r["key"]] = r
        for k in cfg["models"]:
            roots[k] = table
            dirs[k] = d
    check(set(dirs)==set(MODELS),"cohorts")
    report = dict(config=config,models={k:{} for k in MODELS},paired={},checks=checks)
    stats = report["models"]
    contrasts = report["paired"]
    seeds = read(BASE/"full.json")
    runs = {}
    cases = list(rows("C"))
    tactical = {}
    for k in MODELS:
        d = dirs[k]
        data = [r for path in d.glob(f"A-{k}-*.json") for r in read(path)]
        check(len(data)==len(seeds)==2000 and all(not r["errors"] for r in data),"games")
        checks["full_runs"]+=sum(r["checked"] for r in data)
        runs[k] = {r["seed"]:r for r in data}
        check(set(runs[k])==set(seeds),"seed coverage")
        done = [r for r in data if r["end"]!="limit"]
        stats[k]["A"] = dict(completed=len(done),timeouts=len(data)-len(done),
                             passes=[sum(r["passed"]>=act for r in done) for act in (1,2,3)],
                             arrivals=[sum(act in r["boss"] for r in done) for act in (1,2,3)],
                             mean_floor=float(np.mean([r["floor"] for r in done])))
        stats[k]["B"] = mechanics(read(d/f"B-{k}.json"))
        t = read(d/f"C-{k}.json")
        tactical[k] = t
        check(len(t)==len(cases)==2000,"puzzles")
        by_kind = defaultdict(Counter)
        for c in cases:
            g = t[c["id"]]
            for kind in ("all",c["family"]):
                by_kind[kind].update(total=1,first=int(g["first"]),complete=int(g["miss"] is None))
        stats[k]["C"] = dict(by_kind)
    check(all(stats["F6-087"]["C"][k]==v for k,v in read(BASE/"tactical_scores.json").items()),"C parity")
    shared = [s for s in seeds if all(runs[k][s]["end"]!="limit" for k in MODELS)]
    report["shared_games"] = len(shared)
    contrasts["A-final_arrival"] = paired([[3 in runs[k][s]["boss"] for k in MODELS] for s in shared],shared)
    for k in MODELS:
        stats[k]["A"]["shared_arrivals"] = [sum(act in runs[k][s]["boss"] for s in shared)
                                            for act in (1,2,3)]
        stats[k]["A"]["shared_passes"] = [sum(runs[k][s]["passed"]>=act for s in shared)
                                          for act in (1,2,3)]
    for act in (1,2,3):
        contrasts[f"A-pass{act}"] = paired([[runs[k][s]["passed"]>=act for k in MODELS] for s in shared],shared)
    contrasts["C-complete"] = paired([[tactical[k][c["id"]]["miss"] is None for k in MODELS]
                                      for c in cases],[c["id"] for c in cases])
    refreshed = Counter()
    for group,n in zip("DEF",[2000,2000,1000]):
        items = list(rows(group))
        check(len(items)==n,"panel size")
        answers = {} if group=="D" else {r["fingerprint"]:r for r in rows(group+"-answers")}
        values = defaultdict(list)
        for item in items:
            key = item["fingerprint"]
            if group!="D":
                check(answers[key]["status"]!="truncated","censored")
            refreshed[group]+=int(roots[MODELS[0]][key]["refreshed"])
            for k in MODELS:
                r = roots[k][key]
                check((item["seed"],item["kind"])==(r["seed"],r["kind"]),"root alignment")
                values[k].append(project_root(r,r["data"][k],answers.get(key)))
        for k in MODELS:
            by_kind = defaultdict(list)
            for item,record in zip(items,values[k],strict=True):
                by_kind[item["kind"]].append(record)
                by_kind["all"].append(record)
            stats[k][group] = {kind:dict(n=len(v),**aggregate(v)) for kind,v in by_kind.items()}
        for metric in dict(D=["survived","hp_cost"],E=["act_clear"],F=["mse"])[group]:
            contrasts[group+"-"+metric] = paired(list(zip(*[[r[metric] for r in values[k]] for k in MODELS])),
                                                 [r["seed"] for r in items])
        if group=="E":
            contests = {}
            for a,b in PAIRS:
                different, all_moves = Counter(), Counter()
                for item in items:
                    key = item["fingerprint"]
                    i,j = answers[key]["moves"]
                    x,y = (roots[MODELS[m]][key]["data"][MODELS[m]] for m in (a,b))
                    if (x["p"][i]>=x["p"][j])!=(y["p"][i]>=y["p"][j]):
                        different[item["kind"]]+=1
                    if x["move"]!=y["move"]:
                        all_moves[item["kind"]]+=1
                contests[MODELS[b]+" vs "+MODELS[a]] = dict(pair_switches=different,free_switches=all_moves)
            report["macro_changes"] = contests
        if group=="D":
            for kind in ("boss1","boss2","boss3"):
                ids = [i for i,r in enumerate(items) if r["kind"]==kind]
                contrasts["D-"+kind] = paired([[values[k][i]["survived"] for k in MODELS] for i in ids],
                                              [items[i]["seed"] for i in ids])
    report["refreshed"] = refreshed
    checks["errors"] = 0
    (REPORT/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
