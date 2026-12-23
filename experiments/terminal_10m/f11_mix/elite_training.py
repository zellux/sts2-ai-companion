"""Run on the training host with boost/ as cwd. Emit aggregate A0 counts only."""
import json
from pathlib import Path

windows = {}
for start in (1,26):
    data = [row for i in range(start,start+10)
            for row in json.loads(Path(f"runs-{i:03}.json").read_text()) if row["ascension"]==0]
    assert len({row["seed"] for row in data})==len(data)
    assert {r["traffic"] for r in data} == {"normal","explore"}
    window = windows[f"R{start}-R{start+9}"] = {}
    for mode in ("normal","explore","all"):
        rows = [r for r in data if mode=="all" or r["traffic"]==mode]
        window[mode] = dict(n=len(rows),wins=sum(r["goal_reward"] for r in rows),
                            final=sum(3 in r["arrivals"] for r in rows),
                            trunc=sum(r["truncation"] is not None for r in rows))
print(json.dumps(windows,indent=2))
