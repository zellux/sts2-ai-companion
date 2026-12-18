"""Resume three rounds of online hard-label expert iteration for B, F and H."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from ..protocol import ROOT


def run(module, *args):
    cmd = [sys.executable, "-m", "sts2_rl.optim." + module, *map(str, args)]
    print(datetime.datetime.now(), " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(PYTHONPATH="python", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    base = Path("experiments/it14_smoke/loop" if args.smoke else "experiments/it14_online")
    base.mkdir(exist_ok=True, parents=True)
    lock = (base / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parents = [Path("experiments/it13_macro") / k for k in ("explore", "kl_f", "kl_h")]
    settings = dict(b=1., f=.3, h=0.)
    for i in range(1, 3 if args.smoke else 4):
        folder = base / f"r{i}"
        children = [folder / k for k in settings]
        for (arm, beta), parent, out in zip(settings.items(), parents, children):
            data = out / "data"
            prefix = ("S14TEST" if args.smoke else "S14R") + str(i) + "-"
            budget = [8, 2, 2, 1, 2] if args.smoke else [3000, 140, 12, 4, 14]
            n, shards, worlds, horizon, workers = budget
            run("it14_search", "--out", data, "--macro", parent / "pkg", "--prefix", prefix,
                "--n", n, "--shards", shards, "--worlds", worlds, "--horizon", horizon, "--workers", workers)
            done = out / "trained.json"
            cfg = json.loads((data / "config.json").read_text())
            key = dict(parent=cfg["parent_sha256"], beta=beta)
            if not done.exists():
                run("it14_distill", "--data", data, "--out", out, "--init", parent / "last.pt", "--beta", beta)
                done.write_text(json.dumps(key))
            if json.loads(done.read_text()) != key:
                raise ValueError(f"Inconsistent parent or beta for {out}")
            manifest = json.loads((out / "pkg/manifest.json").read_text())
            if manifest["onnx_parity"]["top1_match_rate"] != 1 or not (out / "last.pt").exists():
                raise ValueError(f"Incomplete student {out}")
        if not (folder / "paired.json").exists():
            run("it14_eval", "--parents", *parents, "--out", folder, "--n", 8 if args.smoke else 6000,
                "--workers", workers)
        parents = children
        print(datetime.datetime.now(), "completed", folder, flush=True)


if __name__ == "__main__":
    main()
