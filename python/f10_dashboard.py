"""Live metrics for the gamma-one fork, excluding the inherited F9 history."""
import json
import re
import time
from pathlib import Path


PARENT = 800
MILESTONE = 1000


def snapshot(target: Path):
    root = target / "f9_gamma1"
    curve_path = root / "boost/curve.json"
    curve = json.loads(curve_path.read_bytes())
    baseline = json.loads((target / "f9_explore36/boost/curve.json").read_bytes())
    if (curve["config"]["gamma"], curve["config"]["gae_lambda"], baseline["config"]["gamma"]) != (1, .95, .996):
        raise ValueError("unexpected comparison")
    rows = []
    for batch in curve["training"][PARENT:]:
        r = batch["round"]
        if r != PARENT + len(rows) + 1:
            raise ValueError("non-contiguous F10 history")
        prior = baseline["training"][r - 1] if r <= len(baseline["training"]) else None
        if prior and (prior["first"], prior["size"]) != (batch["first"], batch["size"]):
            raise ValueError("unmatched seed range")
        traffic = json.loads((root / f"boost/traffic-{r:03}.json").read_bytes())
        rows.append(dict(
            round=r - PARENT, checkpoint_round=r,
            **{key: batch[key] for key in ("wins", "size", "seconds", "inputs_checked",
                                          "input_errors", "policy_kl", "optimizer_steps")},
            normal=traffic["normal"]["wins"], explore=traffic["explore"]["wins"],
            baseline=prior["wins"] if prior else None))
    # The trainer uses absolute rounds for seeds, schedules and checkpoint filenames.
    status = re.sub(r"第 (\d+) 轮", lambda m: f"第 {int(m[1]) - PARENT} 轮", curve["status"])
    if status not in ("完成", "暂停") and time.time() - curve_path.stat().st_mtime > 1200:
        status = "超过 20 分钟未更新"
    evaluations = []
    goal = (len(rows) // MILESTONE + 1) * MILESTONE
    for r in range(PARENT + 100, PARENT + len(rows) + 1, 100):
        path = root / f"eval-{r}.json"
        if path.is_file():
            report = json.loads(path.read_bytes())
            if report["round"] != r:
                raise ValueError("evaluation checkpoint mismatch")
            evaluations.append(dict(report, round=r - PARENT, checkpoint_round=r))
    return dict(status=status, updated=curve["updated"], rows=rows, evaluations=evaluations,
                parent=PARENT, goal=goal, baseline_round=len(baseline["training"]))
