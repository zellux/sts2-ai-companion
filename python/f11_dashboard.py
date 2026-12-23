"""Allowlisted F11 metrics and independent evaluation summaries."""
import json
import time


def snapshot(target):
    root = target / "f11_mix"
    path = root / "boost/curve.json"
    curve = json.loads(path.read_bytes())
    if curve["config"]["experiment"] != "F11" or curve["config"]["input_version"] != 7:
        raise ValueError("wrong arm")
    rows = []
    for i, b in enumerate(curve["training"], 1):
        levels = b["ascensions"]
        if (b["round"] != i or len(levels) != 11 or sum(x["n"] for x in levels) != b["size"]
                or sum(x["wins"] for x in levels) != b["wins"]):
            raise ValueError("inconsistent F11 batch")
        rows.append({k: b[k] for k in ("round", "ascensions", "seconds", "inputs_checked",
                                       "input_errors", "policy_kl", "update_s", "sample_usage")})
    status = curve["status"]
    if status not in ("暂停", "完成") and time.time() - path.stat().st_mtime > 1200:
        status = "超过 20 分钟未更新"
    evaluations = []
    for r in range(0, len(rows)+1, 100):
        report = root / f"eval-{r}.json"
        if report.exists():
            data = json.loads(report.read_bytes())
            if data["round"] != r:
                raise ValueError("checkpoint mismatch")
            evaluations.append(dict(round=r, scores=data["scores"]))
    return dict(rows=rows, goal=400, status=status, updated=curve["updated"], evaluations=evaluations)
