"""Publish verified, disjoint JSONL splits from completed combat shards."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import math
from pathlib import Path

from .env import legal_actions
from .input_guard import InputGuard
from .observation import RunEncoder
from .search_corpus import HALF, choose, digest, fingerprint, split_seed


def restore_ids(row):
    state = row["state"]
    if "_card_instances" in state:
        state["_card_instances"] = {int(k): v for k, v in state["_card_instances"].items()}
    return row


def read_rows(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield restore_ids(json.loads(line))


def validate(row, encoder):
    state, p, scores = row["state"], row["probs"], row["outcomes"]
    n = len(legal_actions(state))
    if (n < 2 or len(p) != n or len(scores) != n or not math.isclose(sum(p), 1, abs_tol=1e-5)
            or any(not 0 <= x <= 1 for x in p) or row["greedy"] != p.index(max(p))
            or any(len(results) != HALF * 2 for results in scores)
            or any(w not in (0, 1) or (hp > 0) != bool(w) or pots < 0
                   for results in scores for w, hp, pots in results)
            or choose(scores, row["greedy"]) != (row["candidate"], row["confirmed"])
            or fingerprint(encoder.encode(state)) != row["fingerprint"]):
        raise ValueError("invalid search row")


def publish(out, runs):
    config = json.loads((out / "config.json").read_text())
    encoder = RunEncoder(f6=True, inputs_v2=True, guard=InputGuard(out / "input-errors"))
    seen, stats = set(), {}
    dest = out / "ready"
    if dest.exists():
        raise FileExistsError(dest)
    tmp = out / "staging"
    tmp.mkdir(exist_ok=True)
    with ExitStack() as stack:
        for split in ("test", "dev", "train"):
            f = stack.enter_context(gzip.open(tmp / f"{split}.jsonl.gz", "wt"))
            counts = stats[split] = Counter()
            for i in range(runs):
                group, seed = split_seed(i)
                if group != split:
                    continue
                with gzip.open(out / split / (seed + ".json.gz"), "rt") as src:
                    shard = json.load(src)
                s = shard["summary"]
                if s["errors"] or s["seed"] != seed or s["split"] != split or s["roots"] != len(shard["rows"]):
                    raise ValueError(seed)
                counts.update(runs=1, checked=s["checked"], timed_out=s["timed_out"])
                for row in shard["rows"]:
                    validate(restore_ids(row), encoder)
                    if shard["actions"][row["step"]] != row["greedy"]:
                        raise ValueError(seed)
                    key = row["fingerprint"]
                    if key in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(key)
                    counts["unique"] += 1
                    if split == "train" and not row["confirmed"]:
                        continue
                    counts["published"] += 1
                    counts[row["state"]["combat"]["room"]] += 1
                    f.write(json.dumps(dict(seed=seed, **row), separators=(",", ":")) + "\n")
            if not counts["published"]:
                raise ValueError(f"empty {split} split")
    hashes = {p.name: digest(p.read_bytes()) for p in tmp.glob("*.jsonl.gz")}
    report = dict(config=config, stats=stats, sha256=hashes)
    (tmp / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    tmp.rename(dest)
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, required=True)
    args = parser.parse_args()
    publish(args.out, args.runs)
