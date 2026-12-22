"""Atomic checkpoints at update boundaries, including optimizer and sampling state."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import torch

from .model import RunTransformer
from .event_inputs import ROLES, SCALES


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
        "input_version": model.inputs.version if model.inputs else 1,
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


def widen_v4(model, weights, optimizer=None, *, from_v4=False):
    """Insert zero columns ahead of old ID columns, preserving AdamW step and all moments."""
    from .visible_v4 import WIDTHS
    if from_v4:
        if not model.v5:
            raise ValueError("v4 parent needs a v5 destination")
        from .visible_v5 import EXTRA as WIDTHS
    if not model.v4:
        raise ValueError("requires v4 destination")
    states = {}
    if optimizer is not None:
        group, = optimizer["param_groups"]
        states = {name: optimizer["state"].get(idx, {}) for name, idx in
                  zip(dict(model.named_parameters()), group["params"], strict=True)}
    for group in dict.fromkeys((*WIDTHS, "pile")):
        name = f"projections.{group}.weight"
        dest = model.projections[group].weight
        offset = model.groups[group][0] - WIDTHS.get(group, 0)
        state = states.get(name, {})
        for container, key in [(weights, name), *((state, k) for k in
                               ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if k in state)]:
            x = container[key]
            expected = offset if not from_v4 and group in ("combat", "pile") else dest.shape[1] - WIDTHS[group]
            if x.shape != (dest.shape[0], expected):
                raise ValueError(f"unexpected parent dimensions for {name} {key}")
            zeros = x.new_zeros(x.shape[0], dest.shape[1] - expected)
            container[key] = torch.cat([x[:, :offset], zeros, x[:, offset:]], dim=1)


def migrate_inputs(model, weights, optimizer=None):
    """Widen legacy tensors in memory, including AdamW moments in parameter order."""
    inputs = model.inputs
    if not inputs or weights["embeddings.card.weight"].shape[0] != inputs.cards:
        return

    states = {}
    if optimizer is not None:
        groups = optimizer["param_groups"]
        if len(groups) != 1:
            raise ValueError("expected one AdamW group in model parameter order")
        states = {name: optimizer["state"].get(i, {}) for name, i in
                  zip(dict(model.named_parameters()), groups[0]["params"], strict=True)}

    def expand(name, axis, count, source=None, target=None):
        shape = list(model.state_dict()[name].shape)
        if inputs.version == 3 and name == "projections.action.weight":
            # The extra role embeddings follow the three existing embeddings.
            # Keep the old moments aligned with those three blocks.
            shape[1] -= len(ROLES) * model.embeddings["card"].embedding_dim
            count += len(SCALES)
        shape[axis] -= count
        state = states.get(name, {})
        for container, key in [(weights, name), *((state, k) for k in
                                ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if k in state)]:
            x = container[key]
            if list(x.shape) != shape:
                raise ValueError(f"unexpected legacy shape for {name} {key}")
            if target:
                x = x.clone()
                src, dst = target
                x[:, dst] = x[:, src]
            # Insert numeric columns before any embedding columns.
            offset = shape[axis] if axis == 0 else model.groups[name.split(".")[1]][0] - count
            before, after = x.split([offset, shape[axis] - offset], dim=axis)
            size = shape.copy()
            size[axis] = count
            new = x.new_zeros(size) if source is None else x.narrow(axis, source, 1).expand(size)
            widened = torch.cat([before, new, after], dim=axis)
            if inputs.version == 3 and name == "projections.action.weight":
                widened = torch.nn.functional.pad(widened, (0, len(ROLES) * model.embeddings["card"].embedding_dim))
            container[key] = widened

    for key, old in (("card", inputs.cards), ("potion", inputs.potions)):
        expand(f"embeddings.{key}.weight", 0, model.embeddings[key].num_embeddings - old, 1)
    for key, start in (("run", inputs.deck), ("pile", 0)):
        expand(f"projections.{key}.weight", 1, model.embeddings["card"].num_embeddings - inputs.cards, start + 1)
    for key, count in inputs.extra.items():
        target = {"hand": (20, 22), "action": (33, 35)}.get(key)
        expand(f"projections.{key}.weight", 1, count, target=target)


def validate_v6(payload):
    from .ancient_inputs import schema
    settings = payload["settings"]
    if (payload.get("input_version") != 6 or settings.get("input_version") != 6
            or settings.get("visible_schema") != schema()):
        raise ValueError("v6 input contract mismatch")


def load_weights(path: Path, model: RunTransformer) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("unsupported checkpoint format")
    weights = dict(payload["model"])
    if model.inputs and model.inputs.version == 6:
        validate_v6(payload)
    if model.v4:
        if (payload.get("input_version") != model.inputs.version
                or payload["settings"].get("input_version") != model.inputs.version):
            raise ValueError("visible layout does not match checkpoint")
    if model.f6 and payload["settings"]["arm"] == "F5":
        # New display columns precede the existing ID embedding.
        key = "projections.relic.weight"
        weights[key] = torch.nn.functional.pad(weights[key], (5, 0))
        for name in ("monster.weight", "strike", "instance.weight"):
            weights[name] = torch.zeros_like(model.state_dict()[name])
    migrate_inputs(model, weights)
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
    path: Path, model: RunTransformer, optimizer: torch.optim.Optimizer, device: torch.device,
    *, from_v3=False, from_v4=False, from_v5=False,
) -> tuple[int, int, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1 or payload["device_type"] != device.type:
        raise ValueError("checkpoint version or device type does not match")
    version = payload.get("input_version", 1)
    expected = model.inputs.version if model.inputs else 1
    if expected == 6 and not from_v5:
        validate_v6(payload)
    if from_v5:
        from .ancient_inputs import schema
        if (from_v3 or from_v4 or expected != 6 or version != 5
                or payload["settings"].get("input_version") != 5
                or payload["settings"].get("visible_schema") != schema(False)):
            raise ValueError("v6 requires a matching v5 parent")
        # Same layout and parameter order. Preserve optimizer moments verbatim.
        expected = 5
    elif from_v4:
        if from_v3 or expected != 5 or version != 4 or payload["settings"]["input_version"] != 4:
            raise ValueError("v5 requires a v4 parent")
        widen_v4(model, payload["model"], payload["optimizer"], from_v4=True)
        expected = 4
    elif from_v3:
        if expected != 4 or version != 3 or payload["settings"].get("input_version") != 3:
            raise ValueError("only v3 to v4 migration is supported")
        widen_v4(model, payload["model"], payload["optimizer"])
        expected = 3
    elif expected in (4, 5, 6) and version != expected:
        raise ValueError("visible layout mismatch on resume")
    if (version not in (1, expected) or payload["settings"].get("input_version", version) != version
            or (payload["settings"].get("arm") in ("F7", "F8", "F9") and version != expected)):
        raise ValueError("unsupported checkpoint input version")
    if model.inputs and (version == 1) != (payload["model"]["embeddings.card.weight"].shape[0] == model.inputs.cards):
        raise ValueError("checkpoint vocabulary and input version disagree")
    migrate_inputs(model, payload["model"], payload["optimizer"])
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return payload["next_seed"], payload["updates"], payload["settings"]
