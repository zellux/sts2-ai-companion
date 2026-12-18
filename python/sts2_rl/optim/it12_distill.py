"""Train the potion student and export a candidate package with real swap parity checks.

PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it12_distill --data experiments/it12_data/search_v1 --out experiments/it12_macro/r1
"""
import json

import numpy as np

from ..protocol import ROOT
from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage7_opt.train_7f_macro import export_7f_macro_onnx
from . import it11_distill
from .it12_potions import PotionEncoder, warm_start


def snapshots(data, swap):
    samples = []
    for path in sorted(data.glob("shard_*.npz")):
        with np.load(path) as shard:
            obs = {k: shard[k] for k in MACRO_OBS_KEYS}
        has_swap = obs["action_feats"][:, :, swap].any(axis=1)
        if not has_swap.any():
            continue
        for i in np.r_[np.flatnonzero(has_swap)[:40], np.flatnonzero(~has_swap)[:40]]:
            samples.append({k: v[i].astype(np.float32) if v.dtype == np.float16 else v[i]
                            for k, v in obs.items()})
        return samples
    raise ValueError("No swap examples for ONNX parity")


def check_complete(data):
    cfg = json.loads((data / "config.json").read_text())
    if not cfg.get("swap_potions"):
        raise ValueError("Expected It-12 swap data")
    seeds = set()
    ids = range(min(cfg["n"], cfg["shards"]))
    if set(data.glob("shard_*.npz")) != {data / f"shard_{k}.npz" for k in ids}:
        raise ValueError("Incomplete or unexpected shard set")
    for k in ids:
        seeds.update(r["seed"] for r in json.loads((data / f"runs_{k}.json").read_text()))
    if seeds != {f"{cfg['prefix']}{i}" for i in range(cfg["n"])}:
        raise ValueError("Unexpected training seeds")


def main(stage="it12-potion-distill", target_fn=None, extra_keys=(), argv=None):
    swap = PotionEncoder().swap

    def anchor_mask(batch):
        # The teacher never saw swaps. Only regularize relative odds of old actions.
        return batch["action_mask"] & (batch["action_feats"][:, :, swap] == 0)

    args = it11_distill.main(init=ROOT / "experiments/it11_macro/distill_v5_r5/last.pt",
                             prepare=warm_start, stage=stage, anchor_mask=anchor_mask,
                             validate=check_complete, target_fn=target_fn, extra_keys=extra_keys, argv=argv)
    manifest = export_7f_macro_onnx(args.out / "last.pt", args.out / "pkg",
                                    snapshots=snapshots(args.data[0], swap),
                                    stage=stage, protocol="run-v5-potion-swap")
    if manifest["onnx_parity"]["top1_match_rate"] != 1:
        raise ValueError("ONNX top-1 mismatch")


if __name__ == "__main__":
    main()
