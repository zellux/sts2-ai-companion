"""Compare F4 collection throughput with frozen weights and training seeds only."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import torch

from combat import Combat
from . import checkpoint
from .curriculum import CurriculumEnv, mixed_assignment
from .env import TrainingSeeds
from .learning import policy_episodes
from .model import RunTransformer
from .observation import RunEncoder
from .train import collection_summary


class TimedCombat(Combat):
    bridge_s = 0.0

    def _request(self, **request):
        start = perf_counter()
        state = super()._request(**request)
        self.bridge_s += perf_counter() - start
        return state


class TimedEncoder(RunEncoder):
    encode_s = 0.0

    def encode(self, state):
        start = perf_counter()
        observation = super().encode(state)
        self.encode_s += perf_counter() - start
        return observation


def measure(model, encoder, device, seeds, targets, workers, rng_seed):
    with ExitStack() as stack:
        engines = [stack.enter_context(TimedCombat()) for _ in range(workers)]
        records = {}
        envs = [CurriculumEnv(e, 2500, targets, records) for e in engines]
        torch.manual_seed(rng_seed)
        encoder.encode_s = 0.0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = datetime.now().isoformat(timespec="milliseconds")
        start = perf_counter()
        runs = policy_episodes(envs, encoder, seeds, model, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        summary = collection_summary(runs, elapsed)
        summary.pop("episodes")
        if len(runs) != len(seeds) or len(records) != len(seeds):
            raise RuntimeError("incomplete collection")
        return dict(workers=workers, started=started, bridge_s=sum(e.bridge_s for e in engines),
                    encode_s=encoder.encode_s, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("target/terminal_10m_mixed"))
    parser.add_argument("--round", type=int, default=96, help="repeat this training seed block")
    parser.add_argument("--workers", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    curve = json.loads((args.run / "curve.json").read_text())
    cfg = curve["config"]
    if cfg["arm"] != "F4" or not 2 <= args.round <= len(curve["training"]):
        parser.error("choose a completed F4 round after round 1")
    if not 4 <= args.size <= cfg["size"] or not all(1 <= w <= args.size for w in args.workers):
        parser.error("require 4 <= size <= round size and 1 <= workers <= size")
    history = curve["training"][:args.round - 1]
    offset = curve["training"][args.round - 1]["first"]
    split = TrainingSeeds(prefix=cfg["seed_prefix"], unbounded=True)
    seeds = [split.at(offset + i) for i in range(args.size)]
    targets = dict(zip(seeds, mixed_assignment(history, args.size, cfg["init_seed"]), strict=True))
    device = torch.device(args.device)
    torch.set_num_threads(1)
    encoder = TimedEncoder()
    model = RunTransformer(encoder).to(device)
    checkpoint.load_weights(args.run / f"tier-{args.round - 1:03d}.pt", model)
    # Initialize the inference kernels before starting the comparison.
    measure(model, encoder, device, seeds[:4], targets, 4, cfg["init_seed"])
    for workers in args.workers:
        result = measure(model, encoder, device, seeds, targets, workers, cfg["init_seed"])
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
