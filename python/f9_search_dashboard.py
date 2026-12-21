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


def dev_results(root):
    """Return paired counts only for this run's verified checkpoint files."""
    path = root / "dev60.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if (report["split"], report["mode"], report["search"], report["character"],
        report["ascension"], report["act1"]) != ("stage6_dev", "greedy", False, "Ironclad", 0, "Overgrowth"):
        return None
    seeds = json.loads((root / "contracts/stage6_3act_seeds.json").read_text())["dev"]
    models = report.pop("models")
    if not models or len(set(seeds)) != 60:
        return None
    results = []
    for epoch, m in enumerate(models):
        ck = root / (f"epoch-{epoch}.pt" if epoch else "../terminal_10m_f8/tier-120.pt")
        runs = m.pop("runs")
        if (m["epoch"] != epoch or [r["seed"] for r in runs] != seeds
                or m.pop("verified_mtime_ns") != ck.stat().st_mtime_ns):
            return None
        wins = {r["seed"] for r in runs if r["phase"] == "victory"}
        valid = {r["seed"] for r in runs if r["phase"] in ("victory","game_over")}
        if not epoch:
            parent, parent_valid = wins, valid
        paired = valid & parent_valid
        acts = [dict(arrived=sum(i in r["arrivals"] for r in runs),
                     passed=sum(i in r["passes"] for r in runs)) for i in (1,2,3)]
        bosses = {}
        for name in {r["boss"] for r in runs if r["boss"]}:
            group = [r for r in runs if r["boss"] == name]
            bosses[name] = dict(arrived=len(group), passed=sum(3 in r["passes"] for r in group))
        limited = sum(r["truncation"] == "step_limit" for r in runs)
        results.append(dict(m, n=len(runs), wins=len(wins), first=sum(r["first"] for r in runs),
                            paired=len(paired), gained=len((wins-parent)&paired), lost=len((parent-wins)&paired),
                            acts=acts, bosses=bosses, timeouts=limited, errors=len(runs)-len(valid)-limited,
                            mean_cleared=sum(r["cleared"] for r in runs)/len(runs),
                            median_cleared=sorted(r["cleared"] for r in runs)[(len(runs)-1)//2]))
    return dict(report, models=results)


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
    try:
        dev = dev_results(root)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        dev = None
    return dict(dev=dev, search_generations=1, teacher="F8-R120 v3", student_search=False,
                groups=groups, processes=processes, totals=totals, shards=len(files), coverage=coverage, finished=finished, epoch=epoch,
                completed=completed, updates=[rows[k] for k in sorted(rows)])
