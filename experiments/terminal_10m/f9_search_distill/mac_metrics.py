"""Publish aggregate collector records only. No samples or checkpoints."""
from pathlib import Path
import hashlib
import json
import re
import subprocess


def publish(host):
    manifest = Path("mac.ids").read_bytes()
    owned = set(map(int, manifest.split()))
    records = {}
    for name in ("high.log", "low.log"):
        path = Path(name)
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            m = re.fullmatch(r"(\d+) \[\d+, \d+, \d+\] \{.*\} errors=\d+", line)
            if m and int(m[1]) in owned:
                k = int(m[1])
                shard = Path(f"data/{k:04}.gz")
                if shard.exists():
                    records[k] = [int(shard.stat().st_mtime), line]
    payload = json.dumps(dict(manifest=hashlib.sha256(manifest).hexdigest(), records=records))
    cmd = """cd ~/projects/sts2-terminal-10m/target/f9_search_distill &&
    python3 -c 'import sys,json,pathlib,hashlib,tempfile,os
p=pathlib.Path
s=sys.stdin.read()
if json.loads(s)["manifest"]!=hashlib.sha256(p("mac.ids").read_bytes()).hexdigest(): sys.exit(1)
with tempfile.NamedTemporaryFile(mode="w",dir=".",delete=False) as f: f.write(s)
os.replace(f.name,"mac.metrics.json")'"""
    subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=8", host, cmd],
                   input=payload, text=True, check=True, timeout=20)
    return len(records)
