"""Fresh paired trials for training plans only. No tuning or new plan selection."""
import argparse
import json
from pathlib import Path
import time

import torch
from combat import Combat
from . import multistep as ms, search_corpus as sc
from .multi_collect import read
from .search_index import restore_ids

EXTRA = 24


def robust(mode, arms):
    if not arms or len(arms) != 3 or not arms[2]["changed"]:
        return False
    if any(len(a["scores"]) != EXTRA for a in arms):
        raise ValueError("partial replication")
    for control in arms[:2]:
        if not ms.improves(mode, arms[2], control):
            return False
        delta = ms.totals(arms[2])[0] - ms.totals(control)[0]
        if delta == 1:
            return False
        # Reject improvements driven by a single lucky branch.
        width = 1 if mode == "map" else 2
        signs = [(a[:width] > b[:width]) - (a[:width] < b[:width])
                 for a, b in zip(arms[2]["scores"], control["scores"], strict=True)]
        if sum(signs) < 2:
            return False
    return True


def key(row):
    return f'{row["mode"]}-{row["base"]}'


@torch.inference_mode()
def check(path, out):
    data = read(path)
    seed = data["summary"]["seed"]
    if data["summary"]["split"] != "train":
        raise ValueError("training split only")
    sc.checked = 0
    results = {}
    with Combat() as engine:
        current = engine.run_reset(seed)
        cursor = 0
        for row in data["rows"]:
            if not row["confirmed"]:
                continue
            while cursor < row["step"]:
                sc.encoder.guard(current)
                sc.checked += 1
                current = engine.run_step(data["actions"][cursor])
                cursor += 1
            state = restore_ids(row)["state"]
            if current != {k: v for k,v in state.items() if k != "_card_instances"}:
                raise ValueError("trial state mismatch")
            if row["mode"] == "map":
                engine.run_save("root")
            greedy = ms.best(sc.predict([state])[0])
            if greedy != ms.best(row["probs"]):
                raise ValueError("baseline mismatch")
            first = row["first"]
            plans = [(greedy, None), (first, None), (first, row["style"])]
            base = row["base"] + ms.DISCOVERY + ms.VERIFY
            arms = ms.simulate(engine, row["mode"], state, plans, base, EXTRA)
            results[key(row)] = dict(base=base, arms=arms, passed=robust(row["mode"], arms))
    result = dict(seed=seed, checked=sc.checked, errors=0, source=sc.digest(path.read_bytes()), results=results)
    dest = out/"replication"/(seed+".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":")))
    tmp.replace(dest)
    if results:
        print(seed, sc.checked, "checked, 0 errors", {k:v["passed"] for k,v in results.items()}, flush=True)


def main():
    from .multi_publish import setup
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    config = setup(args.out)
    import combat
    sc.init(combat.ENGINE, args.out, args.weights, config["weights"])
    dest = args.out/"replication"
    dest.mkdir(exist_ok=True)
    while True:
        done = (args.out/"collected").exists()
        for path in sorted((args.out/"train").glob("*.json.gz")):
            if not (dest/path.stem).exists():
                check(path, args.out)
        if not args.follow or done:
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
