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
    model.load_state_dict(payload["model"])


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
