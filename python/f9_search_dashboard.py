"""Read aggregate F9A dashboard data without opening samples or checkpoints."""
import ast
from collections import Counter
from pathlib import Path
import re


def running(pid, script):
    try:
        return script.encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False


def snapshot(root):
    totals = Counter()
    rows = {}
    shards = {}
    processes = {}
    epoch = completed = 0
    shard = None
    for role, name in (("collector", "collect"), ("trainer", "train")):
        log = root / f"{name}.log"
        processes[name] = dict(active=False, updated=int(log.stat().st_mtime))
        for line in log.read_text(errors="replace").splitlines():
            words = line.split()
            if len(words) >= 2 and words[0] == role and words[1].isdigit():
                processes[name]["active"] = running(words[1], name + ".py")
            if name == "collect":
                match = re.fullmatch(r"(\d+) \[(\d+), (\d+), (\d+)\] (\{.*\}) errors=(\d+)", line)
                if match:
                    k, changed, same, other, stats, errors = match.groups()
                    shards[int(k)] = dict(ast.literal_eval(stats), changed=int(changed),
                                          same=int(same), other=int(other), errors=int(errors))
            elif line.startswith("epoch complete "):
                completed = int(words[2])
            elif re.fullmatch(r"epoch \d+ shard \d+", line):
                epoch, shard = int(words[1]), int(words[3])
            elif line.startswith("saved ") and " example " in line:
                step = int(words[1])
                rows[step] = dict(step=step, epoch=epoch, shard=shard,
                                  loss=float(words[5]), grad=float(words[7]), delta=float(words[9]))
    # Completion order matters because the collector writes out of seed order.
    groups = []
    for index, item in enumerate(shards.values()):
        totals.update(item)
        if index % 16 == 0:
            groups.append(Counter())
        groups[-1].update(item)
        groups[-1]["shards"] += 1
    return dict(groups=groups, processes=processes, totals=totals, shards=len(shards), epoch=epoch,
                completed=completed, updates=[rows[k] for k in sorted(rows)])
