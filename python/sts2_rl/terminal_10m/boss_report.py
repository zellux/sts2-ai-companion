"""Aggregate fixed Boss entries. Keep repeated attempts together when resampling."""
import argparse
import json
from pathlib import Path

import numpy as np

from .boss_bench import sha


def collect(root, source, stages, count, batch, samples):
    report = {"starts": count, "samples": samples, "batches": [], "models": {}, "entries": []}
    for start in range(0, count, batch):
        n = min(batch, count - start)
        path = root / f"{source}-{start}-{n}.json"
        panel = json.loads(path.read_text())
        if report.setdefault("meta", panel["meta"]) != panel["meta"]:
            raise ValueError("mixed environments")
        if [r["seed"] for r in panel["rows"]] != [f"BOSSTESTV1{i}" for i in range(start, start+n)]:
            raise ValueError("wrong seed panel")
        entries = [r for r in panel["rows"] if "entry" in r]
        # Publish coarse resource groups without the private states or action logs.
        report["entries"].extend([r["seed"], r["boss"], r["entry"],
                                  int(4*r["hp"] >= 3*r["max_hp"]), int(r["potions"] >= 2)]
                                 for r in entries)
        checked = {"prefix": panel["checked"]}
        for label in stages:
            saved = json.loads(path.with_suffix(f".{label}.json").read_text())
            model = report["models"].setdefault(label, dict(sha=saved["checkpoint"], outcomes=[]))
            if (saved["panel"] != sha(path) or saved["checkpoint"] != model["sha"]
                    or (label == source and model["sha"] != panel["meta"]["source_sha"])):
                raise ValueError("mismatched checkpoint or panel")
            wins = np.array(saved["wins"][:samples+1])
            if (wins.shape != (samples + 1, len(entries)) or not np.isin(wins, (0, 1)).all()
                    or len(saved["checked"]) < samples + 1):
                raise ValueError("incomplete attempts")
            model["outcomes"].extend("".join(map(str, row)) for row in wins.T)
            checked[label] = sum(saved["checked"][:samples+1])
        report["batches"].append(dict(start=start, checked=checked, errors=0))
    return report


def paired(new, old, draws):
    diff = new.astype(float) - old.astype(float)
    lo, hi = np.percentile(diff[draws].mean(1), [2.5, 97.5])
    return f"{100*diff.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"


def table(report):
    bosses = np.array([e[1] for e in report["entries"]])
    n, starts, k = len(bosses), report["starts"], report["samples"]
    if not n:
        raise ValueError("no final Boss arrivals")
    draws = np.random.default_rng(42).integers(n, size=(10000, n))
    wins = {label: np.array([list(x) for x in data["outcomes"]], dtype=int)
            for label, data in report["models"].items()}
    lines = [
        "# Fixed final Boss benchmark",
        "",
        f"Ironclad A0, Overgrowth. {report['meta']['source']} reached {n} final fights "
        f"in {starts} fresh greedy starts. Only the final fight changes across rows.",
        "",
        f"Each entry has one greedy attempt and {k} sampled attempts. Sampled is the mean "
        "over draws. Union counts any win across greedy and sampled attempts with hindsight. "
        "Rescued counts greedy losses won by at least one draw. The final column divides "
        "rescues by all starts to show the potential impact of perfect selection within this budget.",
        "",
        "| Checkpoint | Greedy | Sampled | Union | Rescued | Run gain (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, a in wins.items():
        g, best = a[:, 0].sum(), a.max(1).sum()
        lines.append(f"| {label} | {g}/{n} ({g/n:.1%}) | {a[:,1:].mean():.1%} | "
                     f"{best}/{n} ({best/n:.1%}) | {best-g}/{n-g} | {100*(best-g)/starts:.1f} |")
    lines.extend(["", "## Attempt budget and consistency", "",
                  "Each additional draw is included in order, with perfect hindsight. "
                  "The last column counts greedy wins lost on at least one sampled draw.", "",
                  "| Checkpoint | Greedy wins | " + " | ".join(f"+{i} draws" for i in range(1,k+1)) +
                  " | Vulnerable wins |", "|---|" + "---:|" * (k+2)])
    for label, a in wins.items():
        curve = np.maximum.accumulate(a, axis=1).sum(0)
        lost = (a[:,0] - a.min(1)).sum()
        lines.append(f"| {label} | " + " | ".join(map(str, curve)) + f" | {lost} |")
    lines.extend([
        "", "## Paired changes", "",
        "Percentage points among arrivals with 95% percentile intervals from 10,000 paired "
        "map resamples. These exploratory intervals have no multiple-comparison adjustment.",
        "", "| Later minus earlier | Greedy gains / losses | Greedy | Sampled | Union |",
        "|---|---:|---:|---:|---:|",
    ])
    labels = list(wins)
    pairs = list(zip(labels, labels[1:])) + [(x, labels[-1]) for x in labels[:-2]]
    for old, new in pairs:
        a, b = wins[old], wins[new]
        d = b[:, 0] - a[:, 0]
        lines.append(f"| {new} vs {old} | {(d>0).sum()} / {(d<0).sum()} | "
                     f"{paired(b[:,0], a[:,0], draws)} | "
                     f"{paired(b[:,1:].mean(1), a[:,1:].mean(1), draws)} | "
                     f"{paired(b.max(1), a.max(1), draws)} |")
    lines.extend(["", "## Encounter breakdown", "",
                  "Cells show greedy wins / union wins. The last column counts entries "
                  "where every tested attempt lost.", "",
                  "| Boss | Entries | " + " | ".join(labels) + " | All lost |",
                  "|---|" + "---:|" * (len(labels)+2)])
    any_win = np.maximum.reduce([a.max(1) for a in wins.values()])
    for name in [*sorted(set(bosses)), "Total"]:
        mask = bosses == name if name != "Total" else np.ones(n, dtype=bool)
        cells = [f"{a[mask,0].sum()} / {a[mask].max(1).sum()}" for a in wins.values()]
        lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) +
                     f" | {(1-any_win[mask]).sum()} |")
    latest = wins[labels[-1]]
    lines.extend(["", f"## Where {labels[-1]} lost", "",
                  "These groups overlap. Entry resources correlate with earlier play and build strength. "
                  "The contrasts are descriptive. Other rescues exclude entries already recovered "
                  "by the same checkpoint. Unresolved means no tested continuation won.", "",
                  "| Entry group | Entries | Greedy wins | Own rescues | Other rescues | Unresolved |",
                  "|---|---:|---:|---:|---:|---:|"])
    groups = {name: bosses == name for name in sorted(set(bosses))}
    for i, names in [(3, ("HP below 75%", "HP at least 75%")), (4, ("0–1 potions", "2+ potions"))]:
        for flag, name in enumerate(names):
            groups[name] = np.array([e[i] == flag for e in report["entries"]])
    groups["Total"] = np.ones(n, dtype=bool)
    for name, mask in groups.items():
        g = latest[mask, 0].sum()
        own = latest[mask].max(1).sum()
        total = any_win[mask].sum()
        lines.append(f"| {name} | {mask.sum()} | {g} | {own-g} | {total-own} | {mask.sum()-total} |")
    lines.extend(["", "## Validation", "",
                  "| First seed index | Prefix decisions | Fight decisions | Input errors |",
                  "|---|---:|---:|---:|"])
    for batch in report["batches"]:
        checked = batch["checked"]
        lines.append(f"| {batch['start']} | {checked['prefix']} | "
                     f"{sum(checked.values())-checked['prefix']} | {batch['errors']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("target/boss_bench"))
    parser.add_argument("--source", default="F7-340")
    parser.add_argument("--stages", nargs="+", required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.stages)) != len(args.stages) or min(args.count, args.batch, args.samples) < 1:
        parser.error("use distinct checkpoints and positive panel sizes")
    report = collect(args.root, args.source, args.stages, args.count, args.batch, args.samples)
    text = table(report)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "benchmark.md").write_text(text)


if __name__ == "__main__":
    main()
