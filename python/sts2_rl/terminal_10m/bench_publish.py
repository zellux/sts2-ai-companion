"""Audit all six panels, assemble local answer files and write a small public manifest."""
from collections import Counter
import gzip
import json
from pathlib import Path

from . import search_corpus as sc
from .bench_v1 import OUT, CAPS, setup, atomic, seed_for
from .bench_select import GROUPS, panel, prior_fingerprints
from .bench_label import N, arms, estimate
from .bench_tactics import QUOTAS, TACTICAL
from .search_index import read_rows
from .env import legal_actions, TrainingSeeds

REPORT = Path("experiments/terminal_10m/benchmark_v1")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    data = gzip.open(path,"rb").read() if path.suffix==".gz" else path.read_bytes()
    return sc.digest(data)


def write_rows(path, rows):
    tmp = path.with_suffix(".part")
    with gzip.open(tmp,"wt") as f:
        for r in rows:
            f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)


def check_label(row, label, stats):
    macro = row["panel"]=="E"
    p = label["policy"]
    require(len(p)==len(legal_actions(row["state"])) and abs(sum(p)-1)<1e-5,"policy")
    moves = arms(row["kind"],row["state"],p) if macro else [p.index(max(p))]
    require(label["moves"]==moves and len(set(moves))==(2 if macro else 1),"arm mismatch")
    require(len(set(label["worlds"]))==N and len(label["values"])==5,"model or worlds")
    y = label["outcomes"]
    require(len(y)==N*len(moves) and set(y)<={0,1,None},"outcomes")
    for value,(phase,floor,steps) in zip(y,label["stops"],strict=True):
        if value is not None and (not macro or value==0):
            require(phase==("victory" if value else "game_over"),"terminal")
    for k,v in estimate(y,macro).items():
        require(label[k]==v,"summary mismatch")
    stats[label["status"]]+=1
    stats["branches"]+=len(y)
    stats["truncated_branches"]+=y.count(None)
    stats["without_map_reseed"]+=label["mapped"].count(False)
    if macro:
        stats["any_discordant_pair"]+=int(any(a!=b and None not in (a,b) for a,b in zip(y[::2],y[1::2])))
        stats["nonzero_delta"]+=int(label.get("delta",0)!=0)
    else:
        stats["mixed_outcomes"]+=int(1 in y and 0 in y)


def main():
    setup()
    config = read(OUT/"config.json")
    full = read(OUT/"full.json")
    require(full==[f"QB1FULL{i:06d}" for i in range(2000)],"seed lock")
    old = prior_fingerprints()
    seen, used = set(), set(full)
    checks = {k:Counter() for k in ("collection","selection","replay_and_simulation")}
    runs, ends = {},Counter()
    for path in sorted((OUT/"runs").glob("*.json")):
        data = read(path)
        seed = data["seed"]
        require(seed==path.stem and seed==seed_for(int(seed[7:])) and seed not in used,"seed")
        require(data["checked"]==len(data["actions"]) and not data["errors"],"collection")
        checks["collection"].update(checked=data["checked"],errors=0)
        ends[data["end"]]+=1
        if data["end"]!="step_limit":
            with gzip.open(OUT/"pool"/(seed+".gz"),"rt") as f:
                selection = json.load(f)
            require(not selection["errors"] and selection["checked"]>=data["checked"],"selection")
            checks["selection"].update(checked=selection["checked"],errors=0)
            runs[seed] = data["actions"]
    require(sum(ends.values())>=1100 and not TrainingSeeds().at(0).startswith("QB1"),"pool")
    with gzip.open(OUT/"B.jsonl.gz","rt") as f:
        pairs = Counter(r["group"] for r in map(json.loads,f))
    require(sum(pairs.values())==580,"mechanics")
    with gzip.open(OUT/"C.jsonl.gz","rt") as f:
        cases = list(map(json.loads,f))
    require(Counter(c["family"] for c in cases)==QUOTAS and all(c["accepted"] for c in cases),"puzzles")
    require(len({tuple(sorted(c["hand"])) for c in cases})==len(cases),"hand overlap")
    grades = read(OUT/"tactical_scores.json")
    require({k:v["total"] for k,v in grades.items()}==QUOTAS,"scores")
    panels = {}
    for group,kinds in GROUPS.items():
        rows = list(read_rows(OUT/(group+".jsonl.gz")))
        require(Counter(r["kind"] for r in rows)=={k:CAPS[k] for k in kinds},"quota")
        seeds = sorted({r["seed"] for r in rows})
        require(used.isdisjoint(seeds),"seed overlap")
        used.update(seeds)
        stats, labels, verified = Counter(),{},set()
        for seed in seeds:
            require(seed in runs and panel(int(seed[7:]))==group,"source")
            cache = read(OUT/"labels"/(seed+".json"))
            require(cache["N"]==N and not cache["counts"]["errors"],"verification")
            checks["replay_and_simulation"].update(cache["counts"])
            verified.update(cache["keys"])
            labels.update({r["fingerprint"]:r for r in cache["labels"]})
        require(verified=={r["fingerprint"] for r in rows},"replay coverage")
        require(set(labels)==(set() if group=="D" else verified),"label coverage")
        for r in rows:
            key = r["fingerprint"]
            require(r["panel"]==group and key not in seen and key not in old,"duplicate observation")
            seen.add(key)
            require(key==sc.fingerprint(sc.encoder.encode(r["state"])),"encoding drift")
            if group!="D":
                check_label(r,labels[key],stats)
            if r["extra"]:
                stats["interventions"]+=1
        if group!="D":
            write_rows(OUT/(group+"-answers.jsonl.gz"),[labels[r["fingerprint"]] for r in rows])
        panels[group] = dict(rows=len(rows),seeds=len(seeds),stats=stats)
    write_rows(OUT/"prefixes.jsonl.gz",[dict(seed=s,actions=runs[s]) for s in sorted(used-set(full))])
    names = ["config.json","full.json","tactical_scores.json"]
    names += [k+".jsonl.gz" for k in ["B","C","D","E","F","E-answers","F-answers","prefixes"]]
    manifest = dict(version=1,config=config,full=len(full),mechanics=pairs,tactics=grades,
                    tactical_engine=digest(TACTICAL),pool=ends,worlds=N,panels=panels,checks=checks,
                    unique_roots=len(seen),excluded_prior_observations=len(old),
                    prior_sha256={p.name:digest(p) for p in sorted(Path("target/multi_v1/ready").glob("*.jsonl.gz"))},
                    uncompressed_sha256={name:digest(OUT/name) for name in names})
    REPORT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/"manifest.json",manifest)
    (REPORT/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(panels,checks)


if __name__=="__main__":
    main()
