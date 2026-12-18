"""F5 layout experiment. Compare token budgets on the same sampled decisions."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.distributions import Categorical

from combat import Combat
from .checkpoint import load_weights
from .env import FullRunEnv
from .learning import policy_episodes
from .model import RunTransformer
from .observation import RunEncoder, collate


def compact(model, batch, cap=32, plan=None):
    """Reference implementation only. Keep row boundaries and the original action indices."""
    groups = []
    masks = []
    for i, (name, (_, vocab)) in enumerate(model.groups.items()):
        group = batch[name]
        parts = [group.features]
        parts.extend(model.embeddings[v](ids) for v, ids in zip(vocab, group.ids, strict=True))
        groups.append(model.projections[name](torch.cat(parts, dim=-1)) + model.token_types[i])
        masks.append(group.mask)
    tokens = torch.cat(groups, dim=1)
    if plan is not None:
        row, columns, valid, positions = plan
        seq = tokens[row, columns]
        for block in model.blocks:
            seq = block(seq, src_key_padding_mask=~valid)
        seq = model.norm(seq)
        logits = model.policy_head(seq[row, positions]).squeeze(-1).float()
        return Categorical(logits=logits.masked_fill(~batch["action"].mask, -torch.inf)), model.value_head(
            seq[:, 0]
        ).float()
    mask = torch.cat(masks, dim=1)
    lengths = mask.sum(1)
    # Restore the original order after smaller, independently padded microbatches.
    ordered = torch.argsort(lengths)
    action_mask = batch["action"].mask
    positions = (mask.long().cumsum(1) - 1)[:, -action_mask.shape[1] :]
    logits, values = [], []
    for rows in ordered.split(cap):
        width = int(lengths[rows].max())
        valid = torch.arange(width, device=tokens.device)[None, :] < lengths[rows, None]
        seq = tokens.new_zeros((len(rows), width, tokens.size(-1)))
        seq[valid] = tokens[rows][mask[rows]]
        for block in model.blocks:
            seq = block(seq, src_key_padding_mask=~valid)
        seq = model.norm(seq)
        candidates = seq[torch.arange(len(rows), device=tokens.device)[:, None], positions[rows]]
        logits.append(model.policy_head(candidates).squeeze(-1).float())
        values.append(model.value_head(seq[:, 0]).float())
    restore = torch.argsort(ordered)
    policy = Categorical(logits=torch.cat(logits)[restore].masked_fill(~action_mask, -torch.inf))
    return policy, torch.cat(values)[restore]


def make_plan(model, batch):
    mask = torch.cat([batch[k].mask for k in model.groups], dim=1)
    lengths = mask.sum(1)
    valid = torch.arange(int(lengths.max()), device=mask.device)[None, :] < lengths[:, None]
    columns = torch.zeros_like(valid, dtype=torch.long)
    columns[valid] = mask.nonzero()[:, 1]
    positions = (mask.long().cumsum(1) - 1)[:, -batch["action"].mask.shape[1] :]
    row = torch.arange(len(mask), device=mask.device)[:, None]
    return row, columns, valid, positions


def budget(lengths, batch_size=128, cap=32):
    dense = packed = attention_dense = attention_packed = 0
    for i in range(0, len(lengths), batch_size):
        group = lengths[i : i + batch_size]
        width = int(group.max(0).sum())
        dense += len(group) * width
        attention_dense += len(group) * width**2
        ordered = np.sort(group.sum(1))
        for j in range(0, len(group), cap):
            part = ordered[j : j + cap]
            packed += len(part) * int(part[-1])
            attention_packed += len(part) * int(part[-1]) ** 2
    return dict(
        real=int(lengths.sum()),
        original=dense,
        compact=packed,
        attention_pairs_original=attention_dense,
        attention_pairs_compact=attention_packed,
    )


@torch.no_grad()
def check(model, obs):
    batch = collate(obs, torch.device("cpu"))
    outputs = []
    times = []
    for forward in (model, lambda b: compact(model, b)):
        start = perf_counter()
        policy, values = forward(batch)
        times.append(perf_counter() - start)
        outputs.append((policy.probs, values))
    errors = []
    for a, b in zip(*outputs, strict=True):
        errors.append(float((a - b).abs().max()))
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
    return times, errors


@torch.no_grad()
def gpu_probe(model, obs, batches):
    """Time ready-to-use batches on the live GPU. Include dispatch and synchronization."""
    device = torch.device("cuda")
    model.to(device)
    latency = [[], [], [], []]
    errors = []
    for i in batches:
        batch = collate(obs[i * 128 : i * 128 + 128], device)
        plan = make_plan(model, batch)
        paths = [
            model,
            lambda b: compact(model, b),
            lambda b: compact(model, b, plan=plan),
            lambda b: compact(model, b, plan=make_plan(model, b)),
        ]
        outputs = []
        for path in paths:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                policy, values = path(batch)
                outputs.append((policy.probs, values))
        errors.append(
            [
                [float((a - b).abs().max()) for a, b in zip(outputs[0], out, strict=True)]
                for out in outputs[1:]
            ]
        )
        for j in [0, 1, 2, 3, 3, 2, 1, 0, 2, 0, 3, 1]:
            torch.cuda.synchronize()
            start = perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                paths[j](batch)
            torch.cuda.synchronize()
            latency[j].append(1000 * (perf_counter() - start))
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                batches=batches,
                paths=["original", "split32", "preplanned", "including_plan"],
                bf16_median_ms=np.median(latency, axis=1).tolist(),
                bf16_max_abs_error=np.max(errors, axis=0).tolist(),
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument(
        "--gpu-probe",
        action="store_true",
        help="Use CUDA BF16 for the final timing probe instead of the CPU parity check",
    )
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(900)
    enc = RunEncoder()
    model = RunTransformer(enc, num_value_heads=5, value_logits=True).eval()
    load_weights(args.checkpoint, model)
    with ExitStack() as st:
        envs = [FullRunEnv(st.enter_context(Combat())) for _ in range(min(8, args.games))]
        runs = policy_episodes(
            envs, enc, [f"F5PERFBUDGET{i}" for i in range(args.games)], model, torch.device("cpu")
        )
    obs = [o for r in runs for o in r.observations]
    random.Random(900).shuffle(obs)
    lengths = np.array([[len(o[name].features) for name in enc.groups] for o in obs])
    shape = budget(lengths)
    print(
        json.dumps(
            dict(
                games=len(runs),
                decisions=len(obs),
                truncated=sum(bool(r.end.truncation) for r in runs),
                forced=sum(len(o["action"].features) == 1 for o in obs),
                **shape,
            )
        ),
        flush=True,
    )
    # Warm both paths and exercise the longest candidates as well as random batches.
    longest = int(lengths.sum(1).argmax()) // 128
    batches = sorted(set([*range(min(5, (len(obs) + 127) // 128)), longest]))
    if args.gpu_probe:
        gpu_probe(model, obs, batches)
        return
    check(model, obs[:32])
    results = [check(model, obs[i * 128 : i * 128 + 128]) for i in batches]
    print(
        json.dumps(
            dict(
                batches=batches,
                seconds=np.sum([x[0] for x in results], axis=0).tolist(),
                max_abs_error=np.max([x[1] for x in results], axis=0).tolist(),
            )
        )
    )


if __name__ == "__main__":
    main()
