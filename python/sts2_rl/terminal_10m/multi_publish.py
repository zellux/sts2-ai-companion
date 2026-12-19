"""Check multi-step shards, replay the verified plans, and separate training candidates."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import math
import time
from pathlib import Path

from combat import Combat
from . import multistep as ms, search_corpus as sc
from .env import legal_actions
from .f7 import preflight, configure
from .multi_collect import identity, read
from .observation import RunEncoder
from .multi_recheck import EXTRA, robust, key as trial_key
from .search_index import restore_ids


def validate(row, actions):
    root = restore_ids(row)["state"]
    p, mode = row["probs"], row["mode"]
    if (not math.isclose(sum(p), 1, abs_tol=1e-5) or any(not 0 <= x <= 1 for x in p)
            or len(p) != len(legal_actions(root)) or actions[row["step"]] != ms.best(p)
            or row["fingerprint"] != sc.fingerprint(sc.encoder.encode(root))):
        raise ValueError("root mismatch")
    options = json.loads(json.dumps(ms.plans(mode, p)))
    if [row["first"], row["style"]] not in options or row["proposals"] != len(options):
        raise ValueError("invalid plan")
    stages = row["discovery"], row["verify"]
    for arms, n in zip(stages, (ms.DISCOVERY, ms.VERIFY), strict=True):
        if len(arms) != 3 or not 1 <= arms[2]["changed"] <= n:
            raise ValueError("no alternative continuation")
        for arm in arms:
            if len(arm["scores"]) != n or any(
                    w not in (0, 1) or hp < 0 or (not w and hp) or pots < 0
                    for w, hp, pots in arm["scores"]):
                raise ValueError("invalid outcomes")
    keep = all(ms.improves(mode, arms[2], b) for arms in stages for b in arms[:2])
    if keep != row["confirmed"]:
        raise ValueError("label mismatch")
    if len(row["paths"]) != ms.VERIFY:
        raise ValueError("missing verification worlds")
    keys = {row["fingerprint"]}
    changed = 0
    for path in row["paths"]:
        different = False
        for item in path:
            if type(item) is int:
                continue
            s = restore_ids(item)["state"]
            if not (0 <= item["action"] < len(legal_actions(s)) and 0 <= item["greedy"] < len(legal_actions(s))):
                raise ValueError("action out of bounds")
            if mode == "map":
                if s["phase"] != "map" or s["total_floor"] < root["total_floor"]:
                    raise ValueError("invalid map fork")
            elif s["combat"]["round"] - root["combat"]["round"] != int(mode == "fight"):
                raise ValueError("invalid combat horizon")
            keys.add(sc.fingerprint(sc.encoder.encode(s)))
            different |= item["action"] != item["greedy"]
        changed += different
    if changed != row["verify"][2]["changed"]:
        raise ValueError("changed path count mismatch")
    return keys


def route_pair(row):
    """Potion decisions on a map screen alone cannot establish a route comparison."""
    def fork(state, action):
        choices = state["actions"]
        return (choices[action]["type"] == "choose_node"
                and sum(a["type"] == "choose_node" for a in choices) >= 2)

    root = row["state"]
    return fork(root, row["first"]) and any(
        isinstance(t, dict) and t["state"]["total_floor"] > root["total_floor"]
        and t["action"] != t["greedy"] and fork(t["state"], t["action"])
        for path in row["paths"] for t in path)


def replay(engine, row):
    """Replay every held-out candidate path, without asking the model for actions."""
    root, mode = row["state"], row["mode"]
    macro = mode == "map"
    n = ms.VERIFY
    base = row["base"] + ms.DISCOVERY
    if macro:
        engine.run_save("replay")
        engine.runs_fork("replay", n)
        snaps = engine.runs_step([dict(reseed=base+i, index=row["first"]) for i in range(n)])
        if not all(s.pop("reseed_ok") for s in snaps):
            raise ValueError("missing map reseed")
    else:
        snaps = engine.search_init([row["first"]], worlds=n, seed_base=base, source="run", perfect=False)
    parents = [root]*n
    checked = 0
    for depth in range(max(map(len, row["paths"]))+1):
        cmds = [None]*n
        for j, path in enumerate(row["paths"]):
            if depth > len(path):
                continue
            snap = snaps[j]
            if depth == len(path):
                if ms.finish(mode, snap, root) != row["verify"][2]["scores"][j]:
                    raise ValueError("replay reward mismatch")
                continue
            if macro:
                sc.encoder.advance(parents[j], snap)
                parents[j] = snap
            else:
                # Arena indices are transport metadata. The saved batch had three arms.
                snap["snapshot_id"] = j*3+2
                parents[j] = sc.branch_state(parents[j], snap)
            s = parents[j]
            sc.encoder.guard(s)
            checked += 1
            item = path[depth]
            if isinstance(item, dict) and item["state"] != s:
                raise ValueError("replay state mismatch")
            a = item if type(item) is int else item["action"]
            if not 0 <= a < len(legal_actions(s)):
                raise ValueError("invalid replay action")
            cmds[j] = dict(index=a) if macro else a
        if any(c is not None for c in cmds):
            snaps = engine.runs_step(cmds) if macro else engine.search_step(cmds)
    return checked


def inspect_shard(path, engine, audit_all=False):
    data = read(path)
    meta = data["summary"]
    seed = meta["seed"]
    if (identity(meta["i"]) != (path.parent.name, seed) or path.name != seed+".json.gz"
            or meta["errors"] or Counter(r["mode"] for r in data["rows"]) != meta["completed"]):
        raise ValueError(path)
    cursor, current = 0, engine.run_reset(seed)
    for row in data["rows"]:
        keys = validate(row, data["actions"])
        checked = 0
        if audit_all or row["confirmed"]:
            while cursor < row["step"]:
                sc.encoder.guard(current)
                checked += 1
                current = engine.run_step(data["actions"][cursor])
                cursor += 1
            if current != {k:v for k,v in row["state"].items() if k != "_card_instances"}:
                raise ValueError("prefix mismatch")
            checked += replay(engine, row)
        yield row, keys, checked, seed


def setup(out):
    config = json.loads((out/"config.json").read_text())
    engine, protocol = preflight()
    if (protocol != config["protocol"] or sc.digest(Path(engine).read_bytes()) != config["engine"]
            or any(sc.digest(Path(__file__).with_name(name).read_bytes()) != sha
                   for name, sha in config["sources"].items())):
        raise ValueError("simulator, protocol or collector changed")
    sc.encoder = RunEncoder(f6=True, inputs_v2=True, guard=configure(engine, out))
    return config


def replication(out, path):
    src = out/"replication"/path.stem
    data = json.loads(src.read_text())
    if data["errors"] or data["source"] != sc.digest(path.read_bytes()):
        raise ValueError(f"invalid replication {path}")
    return data


def publish(out):
    config = setup(out)
    dest = out/"ready"
    if dest.exists():
        raise FileExistsError(dest)
    tmp = out/"staging"
    tmp.mkdir(exist_ok=True)
    stats = {}
    held, unique, totals = set(), set(), Counter()
    with Combat() as engine, ExitStack() as stack:
        files = {k: stack.enter_context(gzip.open(tmp/(k+".jsonl.gz"), "wt", compresslevel=3))
                 for k in ("train", "dev", "test", "controls")}
        for split in ("test", "dev", "train"):
            counts = stats[split] = Counter()
            states = set()
            for path in sorted((out/split).glob("*.json.gz")):
                counts["runs"] += 1
                if split == "train":
                    trials = replication(out, path)
                    counts["replication_checks"] += trials["checked"]
                for row, keys, checked, seed in inspect_shard(path, engine):
                    counts["replay_checks"] += checked
                    mode = row["mode"]
                    if mode == "map" and not route_pair(row):
                        counts["other_map"] += 1
                        continue
                    key = mode, row["fingerprint"]
                    if key in unique or not held.isdisjoint(keys):
                        counts["overlap"] += 1
                        continue
                    states.update(keys)
                    unique.add(key)
                    totals[mode] += 1
                    counts[mode] += 1
                    if row["confirmed"]:
                        counts[mode+"_confirmed"] += 1
                    name = split
                    if split == "train":
                        name = "controls"
                        if row["confirmed"]:
                            extra = trials["results"][trial_key(row)]
                            if (extra["base"] != row["base"] + ms.DISCOVERY + ms.VERIFY
                                    or extra["passed"] != robust(mode, extra["arms"])):
                                raise ValueError("replication mismatch")
                            row["replication"] = extra
                            if extra["passed"]:
                                name = "train"
                                counts[mode+"_published"] += 1
                    files[name].write(json.dumps(dict(seed=seed, **row), separators=(",", ":"))+"\n")
            held.update(states)
    if any(totals[k] < q for k, q in ms.QUOTA.items()):
        raise ValueError(f"insufficient disjoint rows: {totals}")
    hashes = {p.name: sc.digest(p.read_bytes()) for p in tmp.glob("*.jsonl.gz")}
    report = dict(config=config, extra_worlds=EXTRA, stats=stats, totals=totals, sha256=hashes)
    (tmp/"manifest.json").write_text(json.dumps(report, indent=2)+"\n")
    tmp.rename(dest)
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    # A concurrent supplementary collection must close before the replication
    # worker drains the last training shard.
    while (out/"routes.pending").exists():
        time.sleep(10)
    (out/"collected").touch()
    for _ in range(180):
        if all((out/"replication"/p.stem).exists() for p in (out/"train").glob("*.json.gz")):
            break
        time.sleep(5)
    publish(out)
