"""Check aggregate denominators and pair signs directly on saved V1 rows."""
from collections import Counter
from pathlib import Path
import json
from compare import CACHE, RAW, EMA, REF, ROOT, v1

r=json.loads(Path("comparison.json").read_text())
h=json.loads(Path("provenance.json").read_text())[-1]
assert h["raw_sha256"]==r["models"][RAW]["sha256"]
assert h["history_sha256"]==r["models"][EMA]["sha256"]
a={}
fixed={}
for m,d in CACHE.items():
    a[m]={x["seed"]:x for p in d.glob(f"A-{m}-*.json") for x in v1.read(p) if x["end"]!="limit"}
    fixed[m]={x["key"]:x["data"][m]["end"]!="game_over" for p in d.glob("roots-*.json")
              for x in v1.read(p) if x["panel"]=="D"}
    assert len(fixed[m])==2000
    assert sum(fixed[m].values())==r["models"][m]["D"]["all"]["wins"]
    assert sum(v["miss"] is None for v in v1.read(d/f"C-{m}.json").values())==r["models"][m]["C"]["all"]["complete"]
for base in (RAW,REF):
    q=r["comparisons"][base]
    shared=set(a[base]) & set(a[EMA])
    counts=Counter((a[base][s]["end"],a[EMA][s]["end"]) for s in shared)
    p=q["A"]["pass3"]
    assert len(shared)==q["A"][EMA]["n"]==q["A"][base]["n"]
    assert counts["game_over","victory"]==p["higher"]
    assert counts["victory","game_over"]==p["lower"]
    assert abs((p["higher"]-p["lower"])/len(shared)-p["delta"])<1e-12
    for model in (base,EMA):
        assert sum(a[model][s]["end"]=="victory" for s in shared)==q["A"][model]["passes"][2]
    print(base,len(shared),p)
    for kind,keys in (("boss3",[x["fingerprint"] for x in v1.rows("D") if x["kind"]=="boss3"]),
                      ("TEST_SUBJECT_BOSS",[x["fingerprint"] for x in v1.rows("D")
                                            if x["state"]["combat"]["encounter"]=="TEST_SUBJECT_BOSS"])):
        c=Counter((fixed[base][k],fixed[EMA][k]) for k in keys)
        pair=q["D"][kind+"_survived"]
        assert (pair["higher"],pair["lower"])==(c[False,True],c[True,False])
for name,path in ((REF,ROOT/"experiments/terminal_10m/benchmark_v1/comparison.json"),
                  (RAW,Path("../f9_v1/comparison.json"))):
    prior=v1.read(path)["models"][name]
    now=r["models"][name]
    assert prior["A"]["passes"]==now["A"]["passes"]
    assert prior["C"]["all"]["complete"]==now["C"]["all"]["complete"]
    for panel,metric in (("D","survived"),("E","act_clear"),("F","mse")):
        assert abs(prior[panel]["all"][metric]-now[panel]["all"][metric])<1e-12
print("Verified both cached baselines and both paired comparisons")
