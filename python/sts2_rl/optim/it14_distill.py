"""Continue a native swap-aware policy from its own latest checkpoint."""
import hashlib
import json

from ..protocol import ROOT
from ..stage7_opt.train_7f_macro import export_7f_macro_onnx
from . import it11_distill
from .it12_distill import check_complete, snapshots
from .it12_potions import PotionEncoder


def main():
    # Unlike It-12 initialization, all parents support swaps. Anchor all legal actions.
    def validate(data):
        cfg = json.loads((data / "config.json").read_text())
        if "subset_ids" in cfg:
            ids = cfg["subset_ids"]
            if not ids or set(data.glob("shard_*.npz")) != {data / f"shard_{k}.npz" for k in ids}:
                raise ValueError("Incomplete screen subset")
            for k in ids:
                rows = json.loads((data / f"runs_{k}.json").read_text())
                if [r["seed"] for r in rows] != [cfg["prefix"] + str(i) for i in range(k, cfg["n"], cfg["shards"])]:
                    raise ValueError("Unexpected subset seeds")
        else:
            check_complete(data)
        if not cfg.get("online"):
            raise ValueError("Expected online search records")

    args = it11_distill.main(stage="it14-online", validate=validate)
    package = args.init.parent / "pkg"
    parent = hashlib.sha256((package / "model.onnx").read_bytes()).hexdigest()
    if any(json.loads((d / "config.json").read_text())["parent_sha256"] != parent for d in args.data):
        raise ValueError("Search and training must use the same parent")
    # A fixed panel includes swaps even when a small trajectory sample has none.
    panel = snapshots(ROOT / "experiments/it13_data/explore", PotionEncoder().swap)
    manifest = export_7f_macro_onnx(args.out / "last.pt", args.out / "pkg",
                                    snapshots=panel,
                                    stage="it14-online", protocol="run-v5-potion-swap")
    if manifest["onnx_parity"]["top1_match_rate"] != 1:
        raise ValueError("ONNX top-1 mismatch")


if __name__ == "__main__":
    main()
