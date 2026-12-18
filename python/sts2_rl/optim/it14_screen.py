"""One update from B with two KL strengths on a fixed subset of the stopped run."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

from .it14_loop import run
from .it14_eval import games, compare

BASE = Path("experiments/it14_screen")
PARENT = Path("experiments/it13_macro/explore")


def subset():
    source = Path("experiments/it14_online/r1/b/data")
    data = BASE / "data"
    data.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "config.json").read_text())
    # Use the first half of shard IDs, independent of completion order and outcomes.
    ids = range(70)
    seeds = []
    for k in ids:
        rows = json.loads((source / f"runs_{k}.json").read_text())
        expected = [cfg["prefix"] + str(i) for i in range(k, cfg["n"], cfg["shards"])]
        if [r["seed"] for r in rows] != expected or any(r["timeout"] for r in rows):
            raise ValueError(f"Unexpected shard {k}")
        seeds.extend(expected)
        for filename in (f"shard_{k}.npz", f"runs_{k}.json"):
            dest = data / filename
            if not dest.is_symlink():
                dest.symlink_to((source / filename).resolve())
    cfg["subset_ids"] = list(ids)
    (data / "config.json").write_text(json.dumps(cfg))
    print(len(seeds), "training runs", flush=True)
    return data


def main():
    data = subset()
    packages = dict(it12=Path("experiments/it12_macro/r1/pkg"), b=PARENT / "pkg")
    for name, beta in (("b1", 1.), ("b03", .3)):
        run("it14_distill", "--init", PARENT / "last.pt", "--data", data, "--beta", beta, "--out", BASE / name)
        packages[name] = BASE / name / "pkg"
    seeds = [f"S12DEV{i}" for i in range(3000)]
    with ProcessPoolExecutor(14) as pool:
        rows = games(pool, list(packages.values()), seeds)
    report = dict(n=len(seeds), prefix="S12DEV", arms={}, differences={})
    wins = {}
    for i, (name, path) in enumerate(packages.items()):
        wins[name] = [row[i][0] for row in rows]
        counts = Counter()
        for row in rows:
            counts.update(row[i][1])
        report["arms"][name] = dict(wins=sum(wins[name]), timeouts=counts.pop("timeouts", 0),
                                    removals=dict(counts), sha256=json.loads((path / "manifest.json").read_text())["onnx_sha256"])
    for name in ("b1", "b03"):
        for ref in ("it12", "b"):
            report["differences"][f"{name}_minus_{ref}"] = compare(wins[name], wins[ref])
    report["differences"]["b03_minus_b1"] = compare(wins["b03"], wins["b1"])
    (BASE / "paired.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
