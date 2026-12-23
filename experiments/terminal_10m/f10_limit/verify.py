"""Audit the full panel before exporting its aggregate report."""
import json
from pathlib import Path

import numpy as np

from report import summarize

root = Path("target/f10_limit")
assert not list((root/"input-errors").glob("*"))
parts = []
for i in range(0,1000,16):
    for a in range(11):
        b = json.loads((root/f"a{a}-{i:04}.json").read_text())
        assert b["level"] == a and b["start"] == i
        assert b["checked"] > 0 and b["errors"] == 0
        assert len(b["rows"]) == min(16,1000-i)
        for r in b["rows"]:
            g,s = r["greedy"],r["search"]
            assert g["bosses"][:1] == s["bosses"][:1]
            assert 0 <= r["overrides"] <= r["searches"]
            assert g["bosses"] or (g == s and not r["searches"])
            for arm in (g,s):
                assert len(arm["bosses"]) <= 1+(a==10)
                assert not arm["win"] or len(arm["bosses"]) == 1+(a==10)
                assert not arm["trunc"] or (arm["steps"]==2500 and not arm["win"])
        parts.append(b)

results = summarize(parts)
assert json.loads(json.dumps(results)) == json.loads((root/"summary.json").read_text())
for a,d in results.items():
    n,g,l = d["n"],d["gains"],d["losses"]
    assert n == 1000 and g-l == d["search"]["wins"]-d["greedy"]["wins"]
    samples = np.random.default_rng(400+a).multinomial(n,[g/n,l/n,1-(g+l)/n],50000)
    d["paired_bootstrap_95_pp"] = np.quantile(100*(samples[:,0]-samples[:,1])/n,[.025,.975]).tolist()
print(json.dumps(dict(manifest=json.loads((root/"manifest.json").read_text()),levels=results),indent=2))
