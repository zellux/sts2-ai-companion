"""Continue F8 with visible card instances and run history, preserving AdamW and RNG."""
import argparse
import json
from pathlib import Path

import torch

from .curve import write
from .model import RunTransformer
from .observation import RunEncoder


def migrate(source: Path, out: Path):
    state = json.loads((source / "state.json").read_text())
    cfg = state["config"]
    path = Path(state["path"])
    data = torch.load(path, map_location="cpu", weights_only=True)
    n = len(state["batches"])
    if (cfg["arm"] != "F8" or cfg.get("card_instances") or cfg.get("remember_run")
            or data["updates"] != n or data["next_seed"] != cfg["first_offset"] + n * cfg["size"]
            or data["settings"] != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])):
        raise ValueError("Expected a consistent F8 checkpoint without memory extensions")
    torch.manual_seed(cfg["init_seed"])
    encoder = RunEncoder(f6=True, f8=True, card_instances=True, remember_run=True)
    model = RunTransformer(encoder, num_value_heads=cfg["num_value_heads"], value_logits=True,
                           damage_head=True, printed_attacks=cfg["printed_attacks"])
    group, = data["optimizer"]["param_groups"]
    names = list(dict(model.named_parameters()))
    old = len(group["params"])
    parameters = set(names)
    saved = [key for key in data["model"] if key in parameters]
    if (names[:old] != saved or group["params"] != list(range(old))
            or names[old:] != ["instance_projection.weight", "run_memory.weight",
                               "run_memory.encode.0.weight", "run_memory.encode.0.bias"]):
        raise ValueError("Unexpected parameter order")
    fresh = model.state_dict()
    for key in names[old:]:
        data["model"][key] = fresh[key]
    model.load_state_dict(data["model"])
    if model.instance_projection.weight.any() or model.run_memory.weight.any():
        raise ValueError("Expected both new projections to start at zero")
    group["params"].extend(range(old, len(names)))
    for settings in (cfg, data["settings"]):
        settings.update(arm="F9", card_instances=True, remember_run=True)
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "initial.pt"
    state.update(path=str(dest), parent=str(path), fork_round=n, parameters=sum(p.numel() for p in model.parameters()))
    torch.save(data, dest)
    write(out / "state.json", json.dumps(state, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    migrate(args.source, args.out)
