"""Compare F5 collation or pipeline variants without modifying training state."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from . import checkpoint, learning, rollout_pool
from .curriculum import MULTI_HEAD, milestone_weights
from .model import RunTransformer
from .observation import Observation, RunEncoder, TokenBatch, collate


def reference_collate(observations: list[Observation], device: torch.device) -> dict[str, TokenBatch]:
    """Pad each group to the largest token count in this minibatch."""
    batch = {}
    for name, first in observations[0].items():
        groups = [obs[name] for obs in observations]
        length = max(len(group.features) for group in groups)
        shape = (len(groups), length)
        features = np.zeros((*shape, first.features.shape[-1]), dtype=np.float32)
        ids = tuple(np.zeros(shape, dtype=np.int64) for _ in first.ids)
        mask = np.zeros(shape, dtype=bool)
        for i, group in enumerate(groups):
            size = len(group.features)
            features[i, :size] = group.features
            mask[i, :size] = True
            for padded, actual in zip(ids, group.ids, strict=True):
                padded[i, :size] = actual
        batch[name] = TokenBatch(
            torch.as_tensor(features, device=device),
            tuple(torch.as_tensor(values, device=device) for values in ids),
            torch.as_tensor(mask, device=device),
        )
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--engines", type=int, default=8)
    parser.add_argument("--pipeline", action="store_true", help="Compare original and packed worker messages")
    args = parser.parse_args()
    if min(args.games, args.procs, args.engines) < 1:
        parser.error("positive games, procs and engines required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    model = RunTransformer(RunEncoder(), num_value_heads=5, value_logits=True).to(device)
    seeds = [f"F5BATCH{i}" for i in range(args.games)]
    targets = dict.fromkeys(seeds, MULTI_HEAD)
    reference = None
    with rollout_pool.ParallelCurriculumPool(args.procs, args.engines, 2500) as pool:
        checkpoint.load_weights(args.checkpoint, model)
        pool.collect(seeds[:2], targets, model, device, bf16=True)
        if args.pipeline:
            cases = [(collate, False), (collate, True)]
        else:
            cases = [(reference_collate, False), (collate, False)]
        for fn, packed in cases + cases[::-1]:
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, fused=True)
            checkpoint.load(args.checkpoint, model, optimizer, device)
            with patch.object(rollout_pool, "collate", fn), patch.object(learning, "collate", fn):
                torch.cuda.synchronize()
                start = perf_counter()
                games, progress = pool.collect(seeds, targets, model, device, bf16=True, packed=packed)
                torch.cuda.synchronize()
                collected = perf_counter()
                data = learning.MultiHeadTrainingBatch.build(games, progress, num_heads=5)
                metrics = learning.update_multihead(
                    model,
                    optimizer,
                    data,
                    device,
                    head_weights=milestone_weights([]),
                    batch_size=128,
                    epochs=1,
                    bf16=True,
                )
                torch.cuda.synchronize()
                end = perf_counter()
            print(
                json.dumps(
                    dict(
                        method=fn.__name__,
                        packed=packed,
                        decisions=len(data.actions),
                        steps=metrics["optimizer_steps"],
                        collect=collected - start,
                        update=end - collected,
                        total=end - start,
                    )
                ),
                flush=True,
            )
            result = (
                [g.summary() for g in games],
                progress,
                data.actions,
                data.old_log_probs,
                data.old_values,
                data.returns,
                data.advantages,
                data.masks,
                metrics,
                torch.get_rng_state(),
                torch.cuda.get_rng_state(),
                {
                    idx: {
                        key: value.cpu() if isinstance(value, torch.Tensor) else value
                        for key, value in state.items()
                    }
                    for idx, state in optimizer.state_dict()["state"].items()
                },
                {k: v.cpu() for k, v in model.state_dict().items()},
            )
            if reference is None:
                reference = result
            else:
                if result[:2] != reference[:2]:
                    raise AssertionError("episode or milestone mismatch")
                torch.testing.assert_close(result[2:], reference[2:], rtol=0, atol=0)
            del games, progress, data, optimizer, result
    print("Exact rollout, metrics, RNG, optimizer and weight parity across all runs.")


if __name__ == "__main__":
    main()
