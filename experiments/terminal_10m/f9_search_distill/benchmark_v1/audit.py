"""Supplement V1 metrics with natural and fixed boss breakdowns and overlap checks."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from datetime import datetime, timezone


def augment(report, runs, shared, roots, rows, paired):
    main = Path.home() / "projects/sts2-ai-companion"
    base = main / "target/benchmark_v1"
    manifest = main / "experiments/terminal_10m/benchmark_v1/manifest.json"
    assert json.loads(manifest.read_text()) == json.loads((base/"manifest.json").read_text())
    config = report["config"]
    config.update(suite_sha256=sha256(manifest.read_bytes()).hexdigest(), device="Mac Studio CPU FP32",
                  greedy=True, search=False, batch=8, limit=2500, bootstrap=5000, bootstrap_seed=36352,
                  tactical_engine=json.loads(manifest.read_text())["tactical_engine"])
    saved = [p.stat().st_mtime for p in Path("scores").glob("*.json")]
    config.update(started_utc=datetime.fromtimestamp(min(saved), timezone.utc).isoformat(timespec="seconds"),
                  finished_utc=datetime.fromtimestamp(max(saved), timezone.utc).isoformat(timespec="seconds"),
                  script_sha256=sha256(Path("run.py").read_bytes()).hexdigest(),
                  main_revision="33d67b7", runtime_revision="bdfecd855563d629e93893af5966df9bc57f3e40")
    models = list(runs)
    assert models == ["F8-120", "F9A-186"]
    assert len(roots) == 5000
    assert not list(Path("scores/input-errors").glob("*.json"))
    for model, games in runs.items():
        a = report["models"][model]["A"]
        a["limits"] = [s for s, r in games.items() if r["end"] == "limit"]
        a["natural"] = {}
        for r in games.values():
            assert r["end"] in ("victory", "game_over", "limit")
            assert (r["final"] is not None) == (3 in r["boss"])
        for s in shared:
            r = games[s]
            if r["final"]:
                stat = a["natural"].setdefault(r["final"], dict(n=0, wins=0))
                stat["n"] += 1
                stat["wins"] += int(r["end"] == "victory")
        assert sum(t["n"] for t in a["natural"].values()) == a["shared_arrivals"][2]
        assert sum(t["wins"] for t in a["natural"].values()) == a["shared_passes"][2]
    panels = {panel: set() for panel in "DEF"}
    fixed = {}
    for r in roots.values():
        panels[r["panel"]].add(r["seed"])
    for item in rows("D"):
        if item["kind"] == "boss3":
            name = item["state"]["combat"]["encounter"]
            fixed.setdefault(name, []).append(roots[item["fingerprint"]])
    assert sum(map(len, fixed.values())) == 450
    for name, cases in fixed.items():
        for m in models:
            report["models"][m].setdefault("fixed_bosses", {})[name] = dict(
                n=len(cases), wins=sum(r["data"][m]["win"] for r in cases),
                cost=sum(r["data"][m]["cost"] for r in cases)/len(cases))
        report["paired"]["D-"+name] = paired(
            [[r["data"][m]["win"] for m in models] for r in cases], [r["seed"] for r in cases])
    assert sum(map(len,panels.values())) == len(set.union(*panels.values())) == 1090
    all_a = set(runs[models[0]])
    pool = {r["seed"] for r in rows("prefixes")}
    assert pool == set.union(*panels.values()) and not pool & all_a
    training = {f"F9DSTA{i:06}" for i in range(4096)}
    assert not {s.casefold() for s in training} & {s.casefold() for s in pool | all_a}
    f8 = {f"F6HUD{i}" for i in range(293376,354816)}
    assert not {s.casefold() for s in f8} & {s.casefold() for s in pool | all_a}
    report["seed_audit"] = dict(training_prefix="F9DSTA", training_n=len(training),
                                A=len(all_a), overlap=len(training & (pool | all_a)),
                                F8_prefix="F6HUD", F8_n=len(f8), F8_overlap=len(f8 & (pool | all_a)), **{k:len(v) for k,v in panels.items()})
    ans = list(rows("E-answers"))
    assert len(ans) == 2000
    report["E_evidence"] = dict(status=Counter(r["status"] for r in ans),
                                ties=sum(r["delta"] == 0 for r in ans),
                                inconclusive=sum(r["delta"] != 0 and r["status"] == "unresolved" for r in ans))
