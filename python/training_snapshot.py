"""Refresh the offline Terminal 10M dashboard from local round summaries."""
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "F": "curriculum",
    "F2": "curriculum_boss",
    "F2-512": "curriculum_boss512",
    "F3": "curriculum_boss2",
    "F4": "mixed",
    "F5": "f5",
    "F6": "f6",
    "F7": "f7",
}
CONTEXT_ARMS = {
    "A": "overnight",
    "B": "noentropy",
    "C": "kl",
    "D": "branches",
    "E": "success_replay",
}


@lru_cache(maxsize=900)
def outcomes(log, mtime):
    """Logs are immutable once published. Cache only aggregate totals."""
    games = json.loads(log.read_text())
    if isinstance(games, dict):
        games = games["full"]
    return (len(games), sum(g["phase"] == "victory" for g in games),
            *(sum(g["act_index"] >= act or g["phase"] == "victory" for g in games)
              for act in (1, 2)), sum(g["floor"] for g in games))


def rounds(curve, curriculum, folder):
    result = []
    total = 0
    for i, row in enumerate(curve["training"], 1):
        # Early A rows omit size. games, when present, is cumulative.
        n = row["wins"] + row["losses"] + row["truncations"]
        total += n
        if (row["round"] != i or n <= 0 or row.get("size", n) != n
                or row.get("games", total) != total):
            raise ValueError(f"Inconsistent counts at round {i}")
        values = [n, row["wins"], round(row["entropy"], 4), row["truncations"]]
        if curriculum:
            values.extend([round(row["mean_cleared"], 3), row["boss_passes"][0],
                           row["boss_arrivals"][1], row["boss_passes"][1],
                           row["boss_arrivals"][2], row["target"]])
        log = folder / f"runs-{i:03}.json"
        count, wins, act1, act2, floors = outcomes(log, log.stat().st_mtime_ns)
        if count != n or wins != row["wins"]:
            raise ValueError(f"Full-game totals disagree in {log}")
        values.extend([act1, act2, round(floors / n, 3)])
        result.append(values)
    return result


def comparison_data(snapshot):
    """Keep the Wiki usable from file:// without fetching the dashboard or per-run logs."""
    experiments = ROOT / "experiments"
    paired = json.loads((experiments / "terminal_10m/it11_comparison.json").read_text())
    archived = json.loads((ROOT / paired["source"]).read_text())["episodes"]

    def counts(rows):
        return [len(rows), sum(r["a1"] for r in rows), sum(r["a2"] for r in rows),
                sum(r["victory"] for r in rows), sum(r["floor"] for r in rows) / len(rows)]

    baselines = [counts(archived[key]) for key in paired["baseline_arms"].values()]
    history = []
    for i, name in enumerate(("1_A_confirm", "2_r2_confirm", "3_dev", "4_dev", "5_dev"), 1):
        source = experiments / "it11_macro" / f"distill_v{name}3000.json"
        arms = json.loads(source.read_text())["arms"]
        if i == 1:
            history.append(arms["pure"])
        history.append(next(v for k, v in arms.items() if k.startswith("pure:") and f"v{i}_" in k))
    distill = [[3000, *(round(row[k] * 3000) for k in ("a1", "a2", "victory")), row["floor"]]
               for row in history]
    series = {a: [[r[0], r[10], r[11], r[1], r[12]] for r in snapshot[a]] for a in ARMS if a not in ("F6", "F7")}
    return dict(series=series, baselines=baselines, distill=distill)


def refresh_wiki(snapshot):
    page = ROOT / "docs/tutorial-rl-from-scratch.html"
    tag = '<script id="course-data" type="application/json">'
    before, after = page.read_text().split(tag)
    data = comparison_data(snapshot)
    # Keep every round on its own line for small incremental diffs.
    series = data.pop("series")
    groups = [json.dumps(a) + ":[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]"
              for a, rows in series.items()]
    payload = json.dumps(data)[:-1] + ',\n"series": {\n' + ",\n".join(groups) + "\n}}"
    page.write_text(before + tag + "\n" + payload + "\n" + after[after.index("</script>"):])


def evaluations():
    """Require deterministic evaluations on the exact Stage 6 development split."""
    seeds = set(json.loads((ROOT / "contracts/stage6_3act_seeds.json").read_text())["dev"])
    target = ROOT / "target"
    sources = {"F5": target / "retired-f6-f10-3dc137b/f6_eval",
               "F6": target / "f6_eval", "F7": target / "f7_eval"}
    points = []
    for arm, folder in sources.items():
        files = sorted(folder.glob(f"terminal_10m_{arm.lower()}-tier-*.json"))
        if arm != "F5":
            files.insert(0, folder / ("f6-initial.json" if arm == "F6" else "terminal_10m_f7-initial.json"))
        for path in files:
            row = json.loads(path.read_text())
            if (row["split"] != "stage6_dev" or row["config"]["sample"] or row["runs"] != len(seeds)
                    or {e["seed"] for e in row["episodes"]} != seeds or row["truncations"]
                    or len(row["episodes"]) != len(seeds)
                    or sum(e["phase"] == "victory" for e in row["episodes"]) != row["wins"]):
                raise ValueError(f"Invalid dev panel in {path}")
            step = 0 if path.stem.endswith("initial") else int(path.stem.split("-")[-1])
            points.append([arm, step, row["act1_clears"], row["act2_clears"], row["wins"], row["runs"]])
    return points


def live_data():
    folder = ROOT / "target/terminal_10m_f7"
    curve = json.loads((folder / "curve.json").read_text())
    return dict(F7=rounds(curve, True, folder), dev=evaluations(), date=curve["updated"][:19],
                status=curve["status"])


if __name__ == "__main__":
    snapshot = {}
    for arm, directory in ARMS.items():
        path = ROOT / "target" / f"terminal_10m_{directory}" / "curve.json"
        curve = json.loads(path.read_text())
        snapshot[arm] = rounds(curve, True, path.parent)
    context = []
    for arm, directory in CONTEXT_ARMS.items():
        path = ROOT / "target" / f"terminal_10m_{directory}" / "curve.json"
        c = json.loads(path.read_text())
        rs = rounds(c, False, path.parent)
        sizes = []
        for r in rs:
            if r[0] not in sizes:
                sizes.append(r[0])
        context.append({
            "arm": arm,
            "rounds": len(rs),
            "sizes": " / ".join(str(s) for s in sizes),
            "games": sum(r[0] for r in rs),
            "wins": sum(r[1] for r in rs),
            "truncations": sum(r[3] for r in rs),
        })
    snapshot["context"] = context
    snapshot.update(dev=evaluations(), date=curve["updated"][:19], status=curve["status"])
    page = ROOT / "docs" / "training.html"
    before, after = page.read_text().split('<script id="snapshot" type="application/json">')
    payload = json.dumps(snapshot, separators=(",", ":"))
    page.write_text(before + '<script id="snapshot" type="application/json">' +
                    payload + after[after.index("</script>"):])
    if "--wiki" in sys.argv:
        refresh_wiki(snapshot)
