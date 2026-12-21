"""Validate an uploaded Mac report against the training machine before publication."""
from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import tempfile

root = Path.cwd()
report = json.load(sys.stdin)
seeds = json.loads(Path("contracts/stage6_3act_seeds.json").read_text())["dev"]
for i, model in enumerate(report["models"]):
    ck = Path(f"epoch-{i}.pt" if i else "../terminal_10m_f8/tier-120.pt")
    stamp = ck.stat().st_mtime_ns
    if (i != model["epoch"] or [r["seed"] for r in model["runs"]] != seeds
            or sha256(ck.read_bytes()).hexdigest() != model["sha256"]):
        raise ValueError(f"dev checkpoint or seed mismatch at epoch {i}")
    model["verified_mtime_ns"] = stamp
with tempfile.NamedTemporaryFile(mode="w",dir=root,delete=False) as f:
    json.dump(report,f,allow_nan=False)
os.replace(f.name,root / "dev60.json")
