"""Refresh the offline Terminal 10M dashboard from local round summaries."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "F": "curriculum",
    "F2": "curriculum_boss",
    "F2-512": "curriculum_boss512",
    "F3": "curriculum_boss2",
    "F4": "mixed",
    "F5": "f5",
}
CONTEXT_ARMS = {
    "A": "overnight",
    "B": "noentropy",
    "C": "kl",
    "D": "branches",
    "E": "success_replay",
}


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
        games = json.loads(log.read_text())
        if isinstance(games, dict):
            games = games["full"]
        if len(games) != n or sum(g["phase"] == "victory" for g in games) != row["wins"]:
            raise ValueError(f"Full-game totals disagree in {log}")
        # Use the evaluator's act progression definition across all experiments.
        values.extend(sum(g["act_index"] >= act or g["phase"] == "victory"
                          for g in games) for act in (1, 2))
        values.append(round(sum(g["floor"] for g in games) / n, 3))
        result.append(values)
    return result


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
    snapshot["date"] = curve["updated"][:10]
    page = ROOT / "docs" / "training.html"
    before, after = page.read_text().split('<script id="snapshot" type="application/json">')
    payload = json.dumps(snapshot, separators=(",", ":"))
    page.write_text(before + '<script id="snapshot" type="application/json">' +
                    payload + after[after.index("</script>"):])
