"""Offline policy distillation from F5 paired search, with no-search Boss replays."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random

import torch

from combat import Combat
from .it12_boss_search import load_entries, play
from ..terminal_10m import checkpoint
from ..terminal_10m.evaluate_boss import sha256
from ..terminal_10m.model import RunTransformer
from ..terminal_10m.observation import RunEncoder, collate


def validate(train, probe, digest):
    for data in (train, probe):
        # Opening-only shards predate configurable search spacing.
        data.setdefault("stride", 1)
        data.setdefault("skip", 0)
        if data["checkpoint"] != digest or data["baseline"].keys() != data["teacher"].keys():
            raise ValueError("inconsistent search metadata")
        for row in data["rows"]:
            if row["seed"] not in data["baseline"]:
                raise ValueError("untracked decision")
    if train["baseline"].keys() & probe["baseline"].keys():
        raise ValueError("overlapping entry seeds")
    if any(train[k] != probe[k] for k in ("budget", "worlds", "skip", "stride")):
        raise ValueError("different search settings")


def prepare(data, encoder, device):
    valid = [r for r in data["rows"] if r["wins"] is not None]
    if not valid:
        raise ValueError("no completed search pairs")
    batch = collate([encoder.encode(r["state"]) for r in valid], device)
    target = torch.tensor([r["choice"] for r in valid], device=device)
    margin = torch.tensor([abs(a - b) for a, b in (r["wins"] for r in valid)], device=device)
    changed = torch.tensor([r["choice"] != r["candidates"][0] for r in valid], device=device)
    return batch, target, margin, changed


@torch.no_grad()
def metrics(model, sample):
    batch, target, margin, changed = sample
    policy, _ = model(batch)
    hit = policy.logits.argmax(-1) == target
    p = policy.log_prob(target).exp()
    return dict(decisive_hits=int(hit[margin > 0].sum()), changed_hits=int(hit[changed].sum()),
                mean_changed_probability=float(p[changed].mean()) if changed.any() else None)


def fit(model, sample, epochs, lr):
    batch, target, margin, _ = sample
    if not margin.any():
        raise ValueError("no decisive training pairs")
    model.requires_grad_(False)
    model.blocks[-1].requires_grad_(True)
    model.policy_head.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    with torch.no_grad():
        reference = model(batch)[0]
    for _ in range(epochs):
        policy, _ = model(batch)
        imitation = -(policy.log_prob(target) * margin).sum() / margin.sum()
        anchor = torch.distributions.kl_divergence(reference, policy).mean()
        optimizer.zero_grad(set_to_none=True)
        (imitation + anchor).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()


def compare(before, after):
    return dict(wins=sum(after.values()), gained=sum(after[k] and not v for k, v in before.items()),
                lost=sum(v and not after[k] for k, v in before.items()))


def summarize(data, sample, model):
    _, _, margin, changed = sample
    return dict(entries=len(data["baseline"]), baseline=sum(data["baseline"].values()),
                teacher=compare(data["baseline"], data["teacher"]), roots=len(data["rows"]),
                invalid=len(data["rows"]) - len(margin), decisive=int((margin > 0).sum()),
                changed=int(changed.sum()), before=metrics(model, sample))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "train", "probe", "probe_entries", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("positive epochs and learning rate required")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device(args.device)
    encoder = RunEncoder()
    model = RunTransformer(encoder)
    checkpoint.load_weights(args.weights, model)
    model.eval().to(device)
    train, probe = (json.loads(p.read_text()) for p in (args.train, args.probe))
    digest = sha256(args.weights)
    validate(train, probe, digest)
    entries = load_entries(args.probe_entries, args.weights)
    if entries.keys() != probe["baseline"].keys():
        raise ValueError("probe entries disagree")
    samples = {k: prepare(d, encoder, device) for k, d in (("train", train), ("probe", probe))}
    report = dict(checkpoint=digest, epochs=args.epochs, lr=args.lr,
                  search={k: train[k] for k in ("budget", "worlds", "skip", "stride")})
    for k, d in (("train", train), ("probe", probe)):
        report[k] = summarize(d, samples[k], model)
    fit(model, samples["train"], args.epochs, args.lr)
    for k, sample in samples.items():
        report[k]["after"] = metrics(model, sample)
    outcomes = {}
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(min(16, len(entries)))]
        for start in range(0, len(entries), len(engines)):
            batch = dict(list(entries.items())[start:start + len(engines)])
            _, results = play(engines, batch, model, encoder, device, 1, 0, random.Random(42))
            outcomes.update(results)
    report["student"] = compare(probe["baseline"], outcomes)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(format_version=1, model=model.state_dict()), args.out / "student.pt")
    report["student_sha256"] = sha256(args.out / "student.pt")
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "report.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
