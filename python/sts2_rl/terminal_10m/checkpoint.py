"""Atomic checkpoints at update boundaries, including optimizer and sampling state."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import torch

from .model import RunTransformer


def save(
    path: Path,
    model: RunTransformer,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    next_seed: int,
    updates: int,
    settings: dict,
) -> None:
    payload = {
        "format_version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "device_type": device.type,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "next_seed": next_seed,
        "updates": updates,
        "settings": settings,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_weights(path: Path, model: RunTransformer) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("unsupported checkpoint format")
    weights = dict(payload["model"])
    if model.f6 and payload["settings"]["arm"] == "F5":
        # New display columns precede the existing ID embedding.
        key = "projections.relic.weight"
        weights[key] = torch.nn.functional.pad(weights[key], (5, 0))
        for name in ("monster.weight", "strike", "instance.weight"):
            weights[name] = torch.zeros_like(model.state_dict()[name])
    saved = weights["value_head.weight"].shape[0]
    current = model.value_head.out_features
    if saved == 1 and current > 1:
        # Warm-start F5 from a single-head checkpoint: load shared backbone + policy head strictly
        # and keep the freshly initialized multi-head critic untouched.
        weights.pop("value_head.weight")
        weights.pop("value_head.bias")
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if set(missing) != {"value_head.weight", "value_head.bias"} or unexpected:
            raise RuntimeError(f"unexpected warm-start state_dict diff: missing={missing}, unexpected={unexpected}")
        return
    if saved != current:
        # Evaluation/policy-only consumers adopt the checkpoint's value heads.
        old = model.value_head
        model.value_head = torch.nn.Linear(old.in_features, saved, device=old.weight.device)
        model.num_value_heads = saved
    model.load_state_dict(weights)


def load(
    path: Path, model: RunTransformer, optimizer: torch.optim.Optimizer, device: torch.device
) -> tuple[int, int, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1 or payload["device_type"] != device.type:
        raise ValueError("checkpoint version or device type does not match")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return payload["next_seed"], payload["updates"], payload["settings"]
