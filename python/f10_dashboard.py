"""Live metrics for the gamma-one fork, excluding the inherited F9 history."""
import json
import time
from pathlib import Path


def snapshot(target: Path):
    root = target / "f9_gamma1"
    curve = json.loads((root / "boost/curve.json").read_bytes())
    baseline = json.loads((target / "f9_explore36/boost/curve.json").read_bytes())
    if (curve["config"]["gamma"], curve["config"]["gae_lambda"], baseline["config"]["gamma"]) != (1, .95, .996):
        raise ValueError("unexpected comparison")
    rows = []
    for batch in curve["training"][800:]:
        r = batch["round"]
        if r != len(rows) + 801:
            raise ValueError("non-contiguous F10 history")
        prior = baseline["training"][r - 1] if r <= len(baseline["training"]) else None
        if prior and (prior["first"], prior["size"]) != (batch["first"], batch["size"]):
            raise ValueError("unmatched seed range")
        traffic = json.loads((root / f"boost/traffic-{r:03}.json").read_bytes())
        rows.append(dict(
            **{key: batch[key] for key in ("round", "wins", "size", "seconds", "inputs_checked",
                                          "input_errors", "policy_kl", "optimizer_steps")},
            normal=traffic["normal"]["wins"], explore=traffic["explore"]["wins"],
            baseline=prior["wins"] if prior else None))
    status = curve["status"]
    if status not in ("完成", "暂停") and time.time() - (root / "run.log").stat().st_mtime > 1200:
        status = "超过 20 分钟未更新"
    evaluations = []
    for r in (900, 1000):
        path = root / f"eval-{r}.json"
        if path.is_file():
            evaluations.append(json.loads(path.read_bytes()))
    return dict(status=status, updated=curve["updated"], rows=rows, evaluations=evaluations,
                parent=800, goal=1000, baseline_round=len(baseline["training"]))
