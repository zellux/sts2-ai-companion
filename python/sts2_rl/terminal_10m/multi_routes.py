"""Supplement route coverage on separate seed IDs, using the same search protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

from . import multi_collect as mc
from .multi_publish import route_pair, setup


def extra(i):
    mc.PER_RUN["map"] = 2
    return mc.worker((i, ["map"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--additional", type=int, default=90)
    args = parser.parse_args()
    config = setup(args.out)
    import combat
    params = combat.ENGINE, args.out, args.weights, config["weights"]
    count = 0
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=mc.sc.init, initargs=params) as pool:
        for start in range(2000, 3000, args.workers):
            group = list(range(start, start+args.workers))
            pending = [i for i in group if not mc.shard(args.out, i).exists()]
            for summary in pool.map(extra, pending):
                print(summary, flush=True)
            for i in group:
                data = mc.read(mc.shard(args.out, i))
                count += sum(route_pair(r) for r in data["rows"])
            print("eligible additional routes", count, flush=True)
            if count >= args.additional:
                return
    raise RuntimeError("insufficient additional routes")


if __name__ == "__main__":
    main()
