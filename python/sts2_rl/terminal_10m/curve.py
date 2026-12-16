"""Offline learning curves for fixed-map evaluations and fresh training batches."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import lru_cache
from io import StringIO
import json
from pathlib import Path

import numpy as np


def write(path: Path, text: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def compare(current: list[float], earlier: list[float]) -> dict:
    """Resample maps, retaining all policy draws and both checkpoints together."""
    delta = np.asarray(current) - np.asarray(earlier)
    rng = np.random.default_rng(42)
    means = rng.choice(delta, (10000, len(delta))).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"change_pp": float(delta.mean() * 100), "low_pp": float(lo * 100), "high_pp": float(hi * 100)}


def summarize(reports: list[dict], seeds: list[str], digest: str, step: int) -> dict:
    wins = np.zeros(len(seeds))
    arrivals = 0
    step_limits = 0
    for rng, report in enumerate(reports, 1):
        config = report["config"]
        limited = [e for e in report["episodes"] if e.get("truncation") is not None]
        if (len(limited) != report["truncations"] or any(
                e["truncation"] != "step_limit" or e["terminated"] or e["steps"] != config["max_steps"]
                or e["phase"] in ("victory", "game_over") for e in limited)):
            raise ValueError("invalid or unsupported dev truncation")
        step_limits += len(limited)
        if (report["split"] != "stage6_dev" or config["seed"] != rng
                or not config["sample"] or config["checkpoint_sha256"] != digest
                or [e["seed"] for e in report["episodes"]] != seeds):
            raise ValueError("incomplete or mismatched dev evaluation")
        wins += [e["phase"] == "victory" for e in report["episodes"]]
        arrivals += report["act3_boss_arrivals"]
    return {"round": step, "games": step * 256, "wins": int(wins.sum()),
            "attempts": len(seeds) * len(reports), "arrivals": arrivals, "step_limits": step_limits,
            "map_rates": (wins / len(reports)).tolist(), "sha256": digest}


@lru_cache(maxsize=512)
def paired(current: tuple, earlier: tuple) -> dict:
    return compare(list(current), list(earlier))


def render(out: Path, status: str, batches: list[dict], points: list[dict],
           entropy_coef: float = 0.01, reference: dict | None = None) -> None:
    rows = []
    for i, p in enumerate(points):
        row = {k: v for k, v in p.items() if k != "map_rates"}
        if i:
            row.update(paired(tuple(p["map_rates"]), tuple(points[i - 1]["map_rates"])))
        rows.append(row)
    data = {"status": status, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "training": batches, "dev": rows, "entropy_coef": entropy_coef, "reference": reference}
    write(out / "curve.json", json.dumps(data, indent=2, allow_nan=False))
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=["round", "games", "wins", "attempts", "arrivals",
                                             "act1", "size", "expanded_wins", "expanded_attempts",
                                             "step_limits", "expanded_step_limits",
                                             "change_pp", "low_pp", "high_pp", "sha256"])
    writer.writeheader()
    writer.writerows(rows)
    write(out / "curve.csv", buf.getvalue())
    page = Path(__file__).with_name("curve.html").read_text(encoding="utf-8")
    write(out / "index.html", page.replace("__CURVE_DATA__", json.dumps(data).replace("<", "\\u003c")))
