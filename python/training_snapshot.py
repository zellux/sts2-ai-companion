"""Refresh the offline Terminal 10M dashboard from local round summaries."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "A": "overnight", "B": "noentropy", "C": "kl", "D": "branches",
    "E": "success_replay", "F": "curriculum", "F2": "curriculum_boss",
    "F2-512": "curriculum_boss512", "F3": "curriculum_boss2", "F4": "mixed",
}


def rounds(curve, curriculum):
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
        result.append(values)
    return result


if __name__ == "__main__":
    snapshot = {}
    for arm, directory in ARMS.items():
        path = ROOT / "target" / f"terminal_10m_{directory}" / "curve.json"
        curve = json.loads(path.read_text())
        snapshot[arm] = rounds(curve, arm.startswith("F"))
    snapshot["date"] = curve["updated"][:10]
    page = ROOT / "docs" / "training.html"
    before, after = page.read_text().split('<script id="snapshot" type="application/json">')
    payload = json.dumps(snapshot, separators=(",", ":"))
    page.write_text(before + '<script id="snapshot" type="application/json">' +
                    payload + after[after.index("</script>"):])
