"""Read aggregate F9A dashboard data without opening samples or checkpoints."""
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
import re


def running(pid, script):
    try:
        return script.encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False


def parse(line):
    match = re.fullmatch(r"(\d+) \[(\d+), (\d+), (\d+)\] (\{.*\}) errors=(\d+)", line)
    if match:
        k, changed, same, other, stats, errors = match.groups()
        return int(k), dict(ast.literal_eval(stats), changed=int(changed),
                            same=int(same), other=int(other), errors=int(errors))


def snapshot(root):
    totals = Counter()
    rows = {}
    shards = {}
    processes = {}
    epoch = completed = 0
    shard = None
    for role, name in (("collector", "collect"), ("trainer", "train")):
        log = root / f"{name}.log"
        if not log.exists():
            processes[name] = dict(active=None, updated=None)
            continue
        processes[name] = dict(active=False, updated=int(log.stat().st_mtime))
        for line in log.read_text(errors="replace").splitlines():
            words = line.split()
            if len(words) >= 2 and words[0] == role and words[1].isdigit():
                processes[name]["active"] = running(words[1], name + ".py")
            if name == "collect":
                parsed = parse(line)
                if parsed:
                    shards[parsed[0]] = parsed[1]
            elif line.startswith("epoch complete "):
                completed = int(words[2])
            elif re.fullmatch(r"epoch \d+ shard \d+", line):
                epoch, shard = int(words[1]), int(words[3])
            elif line.startswith("saved ") and " example " in line:
                step = int(words[1])
                rows[step] = dict(step=step, epoch=epoch, shard=shard,
                                  loss=float(words[5]), grad=float(words[7]), delta=float(words[9]))
    files = {int(p.stem): int(p.stat().st_mtime) for p in (root / "data").glob("[0-9][0-9][0-9][0-9].gz")
             if int(p.stem) < 1024 and p.stat().st_size > 0}
    manifest = root / "mac.ids"
    raw = manifest.read_bytes() if manifest.exists() else b""
    owned = set(map(int, raw.split())) & set(range(1024))
    local = files.keys() - owned
    remote = files.keys() & owned
    receipts = root / "mac.received"
    reports = root / "mac.metrics.json"
    meta = json.loads(reports.read_text()) if reports.exists() else {}
    records = meta.get("records", {}) if meta.get("manifest") == hashlib.sha256(raw).hexdigest() else {}
    generated = {}
    details = {}
    for key, (timestamp, line) in records.items():
        k = int(key)
        match = parse(line)
        if k in owned and match and match[0] == k:
            generated[k] = timestamp
            details[k] = match[1]
    if receipts.exists():
        for line in receipts.read_text().splitlines():
            match = re.fullmatch(r"(\d+) [0-9a-f]{64} (\d+) (\d+) (\d+)", line)
            if match:
                k, changed, same, other = map(int, match.groups())
                if k in remote:
                    counts = dict(changed=changed, same=same, other=other)
                    if any(details.get(k, {}).get(key) != n for key,n in counts.items()):
                        details[k] = counts
    shards = {k: v for k,v in shards.items() if k in local}
    shards.update({k: v for k,v in details.items() if k in remote})
    generated_at = max([files[k] for k in local] + list(generated.values()), default=None)
    synced_at = max((files[k] for k in remote), default=None)
    processes["collect"]["updated"] = generated_at
    if owned:
        processes["collect"]["active"] = None
    processes["sync"] = dict(updated=synced_at, active=None)
    coverage = dict(local=len(local), mac=len(remote | generated.keys()), received=len(remote),
                    assigned=len(owned), generated=len(files.keys() | generated.keys()),
                    counts=len(shards), stats=sum("checked" in d for d in shards.values()),
                    generation_known=remote <= generated.keys())
    checkpoint = root / "latest.pt"
    final = root / "epoch-3.pt"
    finished = (completed == 3 and final.is_file() and checkpoint.is_file()
                and checkpoint.samefile(final) and bool(rows) and epoch == 3)
    # Use publication time at the trainer for both sources.
    groups = []
    for index, k in enumerate(sorted(shards, key=lambda k: (files[k], k))):
        item = shards[k]
        totals.update(item)
        if index % 16 == 0:
            groups.append(Counter())
        groups[-1].update(item)
        groups[-1]["shards"] += 1
    return dict(groups=groups, processes=processes, totals=totals, shards=len(files), coverage=coverage, finished=finished, epoch=epoch,
                completed=completed, updates=[rows[k] for k in sorted(rows)])
