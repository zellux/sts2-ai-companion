"""Aggregate elite_probe.py by seed, keeping raw outcomes local."""
from collections import Counter
from pathlib import Path
import json
import numpy as np

root = Path("target/f11_route")
ref = json.loads(Path("target/f11_eval/eval-0.json").read_text())["levels"]["0"]
assert not ref["trunc"] and ref["scheduled"] == 128
assert not list((root/"input-errors").glob("*"))
arms = []
report = {"training": json.loads((root/"windows.json").read_text())}
for a,name in enumerate(("R0","R35","R35_with_R0_distance_choices")):
    rows = [Counter(row) for i in range(0,128,16)
            for row in json.loads((root/f"arm{a}-{i}.json").read_text())]
    assert len(rows)==128 and all(r["checked"] and "win" in r for r in rows)
    for r in rows:
        assert r["new"]-r["old"]==r["add"]-r["drop"]
        assert r["direct"]<=r["forks"] and r["first"]<=r["elite"]
    arms.append(rows)
    report[name] = dict(total=dict(sum(rows,Counter())),n=len(rows))
assert [i for i,r in enumerate(arms[0]) if r["win"]] == sorted(ref["wins"])
rng = np.random.default_rng(35)
indices = rng.integers(0,128,size=(20000,128))


def compare(x):
    d = np.array(x)
    return dict(increased=int(sum(d>0)),decreased=int(sum(d<0)),mean=float(d.mean()),
                paired_95=np.quantile(d[indices].mean(1),[.025,.975]).tolist())


for a,b in [(0,1),(2,1)]:
    report[f"arm{b}_minus_arm{a}"] = {
        k: compare([y[k]-x[k] for x,y in zip(arms[a],arms[b],strict=True)])
        for k in ("win","elite","first")}
for a in (0,1):
    for left,right in [("closer","farther"),("new","old")]:
        report[f"arm{a}_{left}_minus_{right}_per_run"] = compare([r[left]-r[right] for r in arms[a]])
assert all(x["win"]==y["win"] and x["elite"]==y["elite"]
           for x,y in zip(arms[1],arms[2]) if not y["swaps"])
print(json.dumps(report,indent=2))
