"""Score the saved F8 monitor EMA against two independently intersected V1 caches."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, "../f9_v1")
import aggregate as v1

ROOT = Path.home() / "projects/sts2-ai-companion"
RAW, EMA, REF = "F8-120", "EMA-120", "F8-052"
CACHE = {RAW: Path("../f9_v1/scores"), EMA: Path("scores"),
         REF: ROOT / "target/compare363/additional"}
WEIGHTS = {RAW: Path("../terminal_10m_f8/tier-120.pt"), EMA: Path("history-120.pt"),
           REF: ROOT / "target/compare363/target/terminal_10m_f8/tier-052.pt"}
SEEDS = v1.read(v1.BASE / "full.json")


def paired(keys, scores, base):
    v1.MODELS, v1.PAIRS = [base, EMA], [(0, 1)]
    return v1.paired(scores, keys)[f"{EMA} vs {base}"]


def full(model):
    files = sorted(CACHE[model].glob(f"A-{model}-*.json"))
    assert len(files) == 250
    data = {}
    for i, path in enumerate(files):
        batch = v1.read(path)
        assert len(batch) == 8 and {r["seed"] for r in batch} == set(SEEDS[i*8:i*8+8])
        for r in batch:
            assert not r["errors"] and r["end"] in ("victory", "game_over", "limit")
            assert r["checked"] <= 2500 and (r["end"] != "limit" or r["checked"] == 2500)
            data[r["seed"]] = r
    assert len(data) == len(SEEDS) == 2000
    return data


def describe(games):
    natural = defaultdict(Counter)
    for r in games:
        if r.get("final"):
            natural[r["final"]].update(n=1, wins=int(r["end"] == "victory"))
    arrivals = [sum(act in r["boss"] for r in games) for act in (1,2,3)]
    passes = [sum(r["passed"] >= act for r in games) for act in (1,2,3)]
    assert passes[-1] == sum(r["end"] == "victory" for r in games)
    if natural:
        assert sum(t["n"] for t in natural.values()) == arrivals[-1]
        assert sum(t["wins"] for t in natural.values()) == passes[-1]
    return dict(n=len(games), arrivals=arrivals, passes=passes, natural=natural or None,
                mean_floor=sum(r["floor"] for r in games)/len(games))


def main():
    assert sha256(Path("../f9_v1/aggregate.py").read_bytes()).hexdigest() == "fe9f8b5fabcbf80ae737441352a9eeea2cedd9b1436a71674976de6dee3444c2"
    manifest = ROOT / "experiments/terminal_10m/benchmark_v1/manifest.json"
    assert v1.read(manifest) == v1.read(v1.BASE / "manifest.json")
    stamps = [p.stat().st_mtime for p in CACHE[EMA].glob("*.json")]
    runtime = {k: v1.read(CACHE[EMA] / "config.json")[k] for k in ("protocol", "bridge")}
    report = dict(runtime=runtime, device="Mac Studio CPU FP32", search=False, greedy=True,
                  suite_sha256=sha256(manifest.read_bytes()).hexdigest(),
                  tactical_bridge=v1.read(manifest)["tactical_engine"],
                  evaluated_utc=[datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
                                 for t in (min(stamps), max(stamps))],
                  models={}, comparisons={}, bootstrap=5000, bootstrap_seed=36352)
    games, roots, puzzles = {}, {}, {}
    cases = list(v1.rows("C"))
    for model, cache in CACHE.items():
        cfg = v1.read(cache / "config.json")
        assert all(cfg[k] == val for k,val in runtime.items())
        digest = sha256(WEIGHTS[model].read_bytes()).hexdigest()
        assert digest == cfg["models"][model]
        games[model] = g = full(model)
        records = [r for p in cache.glob("roots-*.json") for r in v1.read(p)]
        roots[model] = {r["key"]:r for r in records}
        assert len(records) == len(roots[model]) == 5000 and not any(r["errors"] for r in records)
        puzzles[model] = t = v1.read(cache / f"C-{model}.json")
        assert len(t) == len(cases) == 2000
        tactical = defaultdict(Counter)
        for case in cases:
            result = t[case["id"]]
            for kind in ("all", case["family"]):
                tactical[kind].update(n=1, first=int(result["first"]), complete=int(result["miss"] is None))
        report["models"][model] = dict(
            sha256=digest, timeouts=[s for s in SEEDS if g[s]["end"] == "limit"],
            A=describe([g[s] for s in SEEDS if g[s]["end"] != "limit"]),
            B=v1.mechanics(v1.read(cache / f"B-{model}.json")), C=tactical,
            checks=dict(full=sum(r["checked"] for r in g.values()),
                        replay=sum(r["checked"] for r in records),errors=0))
    for base in (RAW, REF):
        shared = [s for s in SEEDS if all(games[k][s]["end"] != "limit" for k in (base, EMA))]
        panel = {k:describe([games[k][s] for s in shared]) for k in (base, EMA)}
        for act in (1,2,3):
            panel[f"pass{act}"] = paired(shared,[[games[k][s]["passed"] >= act for k in (base,EMA)]
                                                  for s in shared],base)
        report["comparisons"][base] = dict(A=panel, C=paired(
            [c["id"] for c in cases], [[puzzles[k][c["id"]]["miss"] is None for k in (base,EMA)]
                                       for c in cases],base))
    for panel,n in zip("DEF",(2000,2000,1000)):
        items = list(v1.rows(panel))
        assert len(items) == n
        answers = {} if panel=="D" else {a["fingerprint"]:a for a in v1.rows(panel+"-answers")}
        if panel != "D":
            assert len(answers)==n and not any(a["status"]=="truncated" for a in answers.values())
        if panel=="E":
            report["E_evidence"] = dict(status=Counter(a["status"] for a in answers.values()),
                                        equal=sum(a["delta"]==0 for a in answers.values()))
        groups = defaultdict(list)
        values = defaultdict(list)
        for idx,item in enumerate(items):
            key=item["fingerprint"]
            groups["all"].append(idx)
            groups[item["kind"]].append(idx)
            if panel=="D" and item["kind"]=="boss3":
                groups[item["state"]["combat"]["encounter"]].append(idx)
            for m in CACHE:
                r=roots[m][key]
                assert (r["seed"],r["kind"],r["panel"])==(item["seed"],item["kind"],panel)
                assert r["refreshed"]==roots[EMA][key]["refreshed"]
                if panel=="D":
                    assert not r["refreshed"]
                values[m].append(v1.project_root(r,r["data"][m],answers.get(key)))
        for m in CACHE:
            out=report["models"][m][panel]={}
            for kind,indices in groups.items():
                subset=[values[m][i] for i in indices]
                out[kind]=dict(n=len(indices),**v1.aggregate(subset))
                if panel=="D":
                    out[kind]["wins"]=sum(r["survived"] for r in subset)
        for base in (RAW, REF):
            out=report["comparisons"][base][panel]={}
            for metric in {"D":["survived","hp_cost"],"E":["act_clear"],"F":["mse"]}[panel]:
                for kind,indices in groups.items():
                    if kind!="all" and metric!="survived":
                        continue
                    out[kind+"_"+metric]=paired([items[i]["seed"] for i in indices],
                        [[values[m][i][metric] for m in (base,EMA)] for i in indices],base)
    result=report["comparisons"][RAW]["A"]["pass3"]
    report["gate"]=dict(min_delta=.015, positive_lower_bound=True,
                        passed=result["delta"]>=.015 and result["ci95"][0]>0)
    Path("comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(result,report["gate"])


if __name__ == "__main__":
    main()
