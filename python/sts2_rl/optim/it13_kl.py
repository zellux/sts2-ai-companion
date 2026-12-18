"""Compare hard-label students on identical validation observations, grouped by screen."""
import json

import numpy as np
import onnxruntime as ort

from ..protocol import ROOT
from ..stage4.protocol import MACRO_OBS_KEYS
from .it11_search_data import PHASES


def validation(data):
    # Match it11_distill's lexicographic shard order and run-level split.
    runs, offsets = [], {}
    offset = 0
    for path in sorted(data.glob("shard_*.npz")):
        with np.load(path) as shard:
            offsets[path] = offset
            ids = shard["run"] + offset
            runs.extend(ids[shard["net"].astype(bool)])
            offset = int(ids.max()) + 1
    unique = np.unique(runs)
    val = np.random.default_rng(0).choice(unique, len(unique) // 10, replace=False)
    for path, offset in offsets.items():
        with np.load(path) as shard:
            keep = shard["net"].astype(bool) & np.isin(shard["run"] + offset, val)
            if not keep.any():
                continue
            inputs = {}
            for key in MACRO_OBS_KEYS:
                v = shard[key][keep]
                inputs[key] = v.astype(np.float32) if v.dtype == np.float16 else v
            yield inputs, shard["phase"][keep], shard["pol"][keep], shard["choice"][keep]


def main():
    root = ROOT / "experiments/it13_macro"
    arms = dict(explore=1., kl_f=.3, kl_g=.1, kl_h=0.)
    sessions = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    for arm, beta in arms.items():
        pkg = root / arm / "pkg"
        cfg = json.loads((pkg / "manifest.json").read_text())["training_config"]
        if cfg["beta"] != beta or cfg["seed"] != 0 or "tau" in cfg:
            raise ValueError(f"Wrong training settings for {arm}")
        sessions[arm] = ort.InferenceSession(str(pkg / "model.onnx"), options, providers=["CPUExecutionProvider"])
    batches = []
    for inputs, phase, pol, choice in validation(ROOT / "experiments/it13_data/explore"):
        predictions = [s.run(["logits"], inputs)[0].argmax(1) for s in sessions.values()]
        batches.append(np.stack([phase, pol, choice, *predictions]))
    phase, pol, choice, *pred = np.concatenate(batches, axis=1)
    override = pol != choice
    report = {}
    for name, selected in [("all", np.ones_like(override)), *[(p, phase == i) for i, p in enumerate(PHASES)]]:
        if not selected.any():
            continue
        report[name] = dict(n=int(selected.sum()), overrides=int((selected & override).sum()), arms={})
        for arm, action in zip(arms, pred):
            matched = selected & (action == choice)
            report[name]["arms"][arm] = dict(
                matched_search=int(matched.sum()), matched_overrides=int((matched & override).sum()),
                changed_from_b=int((selected & (action != pred[0])).sum()))
    print(report["all"])
    (root / "kl_validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
