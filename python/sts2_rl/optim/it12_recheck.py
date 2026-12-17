"""Re-evaluate the pilot's changed actions on fresh paired worlds without refitting."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from combat import Combat
from .it12_boss_search import load_entries, predict, search
from ..terminal_10m import checkpoint
from ..terminal_10m.evaluate_boss import RestoreBossEnv, sha256
from ..terminal_10m.model import RunTransformer
from ..terminal_10m.observation import RunEncoder


def replay(engine, entries, row, history, model, encoder, device):
    seed = row["seed"]
    env = RestoreBossEnv(engine, 2500, entries)
    t = env.reset(seed)
    while not t.done and t.state["snapshot_id"] < row["state"]["snapshot_id"]:
        previous = history.get((seed, t.state["snapshot_id"]))
        if previous:
            if previous["state"] != t.state:
                raise ValueError("earlier search state mismatch")
            action = previous["choice"]
        else:
            p, = predict([t.state], model, encoder, device)
            action = p.index(max(p))
        t = env.step(action)
    if t.done or t.state != row["state"]:
        raise ValueError(f"could not reproduce {seed} snapshot {row['state']['snapshot_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    encoder = RunEncoder()
    model = RunTransformer(encoder)
    checkpoint.load_weights(args.weights, model)
    model.eval().to(device)
    digest = sha256(args.weights)
    results = []
    for offset in (81000, 81064):
        entries = load_entries(args.directory / "entries" / f"{offset}.json", args.weights)
        for arm in ("search", "spread"):
            data = json.loads((args.directory / f"{arm}-{offset}.json").read_text())
            if data["checkpoint"] != digest or data["worlds"] != 4:
                raise ValueError("expected original four-world pilot")
            history = {(r["seed"], r["state"]["snapshot_id"]): r for r in data["rows"]}
            changed = [r for r in data["rows"] if r["choice"] != r["candidates"][0]]
            with ExitStack() as stack:
                roots = []
                for row in changed:
                    engine = stack.enter_context(Combat())
                    replay(engine, entries, row, history, model, encoder, device)
                    # Pilot bases had 60 bits. Allocate disjoint ranges above that region.
                    base = (1 << 61) + 32 * (len(results) + len(roots))
                    roots.append((engine, row["state"], row["candidates"], base))
                scores = search(roots, 32, model, encoder, device)
                for row, root, wins in zip(changed, roots, scores, strict=True):
                    results.append(dict(arm=arm, shard=offset, seed=row["seed"],
                                        snapshot=row["state"]["snapshot_id"], candidates=row["candidates"],
                                        original=row["wins"], base=root[3], fresh=wins))
                print(offset, arm, scores, flush=True)
    with args.out.open("x") as handle:
        json.dump(dict(checkpoint=digest, device=torch.cuda.get_device_name(), rows=results),
                  handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
