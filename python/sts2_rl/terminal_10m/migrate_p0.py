"""Create a separate, resumable F5 run with zero initial weight on the P0 inputs."""

import argparse
import json
from pathlib import Path

import torch

from .model import RunTransformer
from .observation import RunEncoder
from .p0 import EXTRA


def expand(payload, old, new):
    """F5 AdamW uses one parameter group in named_parameters order."""
    old.load_state_dict(payload["model"])
    groups = payload["optimizer"]["param_groups"]
    if len(groups) != 1:
        raise ValueError("expected one F5 optimizer group")
    keys = dict(zip(dict(old.named_parameters()), groups[0]["params"], strict=True))
    for group, size in EXTRA.items():
        name = f"projections.{group}.weight"
        # Numeric features precede embeddings. Preserve the embedding weights at the right.
        offset = old.groups[group][0]
        weights = payload["model"][name]
        moments = payload["optimizer"]["state"][keys[name]]
        for container, key in [(payload["model"], name), (moments, "exp_avg"), (moments, "exp_avg_sq")]:
            x = container[key]
            if x.shape != weights.shape:
                raise ValueError(f"unexpected shape for {name} {key}")
            container[key] = torch.cat((x[:, :offset], x.new_zeros(x.shape[0], size), x[:, offset:]), dim=1)
    new.load_state_dict(payload["model"])


def migrate(source, dest):
    state = json.loads((source / "state.json").read_text())
    cfg = state["config"]
    if cfg["arm"] != "F5" or cfg.get("p0") or cfg["num_value_heads"] != 5:
        raise ValueError("only original F5 runs can be migrated")
    step = len(state["batches"])
    src = source / f"tier-{step:03d}.pt"
    if src.resolve() != Path(state["path"]).resolve():
        raise ValueError("source path mismatch")
    payload = torch.load(src, map_location="cpu", weights_only=True)
    if (
        payload["format_version"] != 1
        or payload["updates"] != step
        or payload["next_seed"] != cfg["first_offset"] + step * cfg["size"]
        or payload["settings"] != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])
    ):
        raise ValueError("source checkpoint mismatch")
    old = RunTransformer(RunEncoder(), num_value_heads=5, value_logits=True)
    new = RunTransformer(RunEncoder(p0=True), num_value_heads=5, value_logits=True)
    expand(payload, old, new)
    cfg["p0"] = payload["settings"]["p0"] = True
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / src.name
    torch.save(payload, path)
    state.update(
        path=str(path),
        parameters=sum(p.numel() for p in new.parameters()),
        migrated_from=str(src),
        p0_start=step + 1,
    )
    (dest / "state.json").write_text(json.dumps(state))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(migrate(args.source, args.destination))
