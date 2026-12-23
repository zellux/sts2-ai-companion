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
    probes = []
    traces = None
    for r in [35, *range(100, len(rows)+1, 100)]:
        path = root / f"disagreement-{r}.json"
        if r > len(rows) or not path.exists() or not (root / "eval-0.json").exists():
            continue
        report = json.loads(path.read_bytes())
        if report["round"] != r or report["reference"] != json.loads((root / "eval-0.json").read_bytes())["sha"]:
            continue
        if r != 35:
            evaluation = root / f"eval-{r}.json"
            if not evaluation.exists() or json.loads(evaluation.read_bytes())["sha"] != report["sha"]:
                continue
        levels = report["levels"]
        current = [levels[a]["trace"] for a in ("0", "5", "10")]
        if traces is None:
            traces = current
        if traces == current:
            probes.append(dict(round=r, levels={a: dict(changed=levels[a]["changed"],
                                                        phases=levels[a]["phases"]) for a in ("0", "5", "10")}))
    rolling = []
    for path in root.glob("lag-*-*.json"):
        report = json.loads(path.read_bytes())
        r, prior = report["round"], report["previous"]
        lag = r - prior
        if (not 0 <= prior < r <= len(rows) or lag not in (10, 50)
                or path.name != f"lag-{lag}-{r}.json" or not probes
                or report["reference"] != json.loads((root / "eval-0.json").read_bytes())["sha"]):
            continue
        levels = {a: dict(changed=report["levels"][a]["changed"], phases=report["levels"][a]["phases"])
                  for a in ("0", "5", "10")}
        rolling.append(dict(round=r, previous=prior, levels=levels))
    rolling.sort(key=lambda x: x["round"])
    return dict(rolling=rolling, disagreements=probes, rows=rows, goal=400, status=status, updated=curve["updated"], evaluations=evaluations)
