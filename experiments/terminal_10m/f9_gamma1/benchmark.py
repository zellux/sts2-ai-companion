"""Build the public dashboard payload from verified local evaluation summaries."""
import json
from pathlib import Path


def metrics(result):
    panels = result["diagnostics"]
    scores = {}
    for key in ("A", "dev", "milestone"):
        group = result["fixed"][key]
        scores[key] = dict(count=group["boost"], n=group["n"], scheduled=group["scheduled"])
    for key, panel, field, total in (("B", "B", "correct", "binary"),
                                     ("first", "C", "first", "n"),
                                     ("complete", "C", "complete", "n")):
        group = panels[panel]["boost"]
        scores[key] = dict(count=group[field], n=group[total])
    for key, panel, field in (("D", "D", "win"), ("hp", "D", "cost"),
                              ("boss", "D-boss3", "win"), ("subject", "D-TEST_SUBJECT_BOSS", "win"),
                              ("E", "E", "reference_clear"), ("F", "F", "reference_mse")):
        group = panels[panel][field]
        scores[key] = dict(value=group["boost"], n=group["n"])
    return scores


def dashboard_report(out: Path, n: int, digest: str):
    parent_dir = out.parent / "eval36_r800"
    reports = []
    for directory, step, sha in (
        (parent_dir, 800, "7e761e3cdbd07f66a775fe12d0940c55b8dc0a2af6dde2de6cf38d18127221d5"),
        (out, n, digest),
    ):
        result = json.loads((directory / "complete.json").read_bytes())
        source = json.loads((directory / "boost.source.json").read_bytes())
        if result["smoke"] or result["milestone"] != step or source["digest"] != sha:
            raise ValueError("evaluation source mismatch")
        reports.append(result)
    parent, current = reports
    return dict(round=n, sha=digest, **current["all"], benchmark=metrics(current),
                parent_benchmark=metrics(parent))
