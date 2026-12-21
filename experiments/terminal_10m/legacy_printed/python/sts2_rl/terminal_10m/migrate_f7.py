"""Fork an F6 boundary without resetting AdamW, sampling or milestone progress."""
import argparse
import json
import math
from pathlib import Path

import torch

from .curve import write
from .model import RunTransformer
from .observation import RunEncoder


def migrate(source: Path, out: Path, coef: float):
    state = json.loads((source / "state.json").read_text())
    cfg = state["config"]
    if cfg["arm"] != "F6" or cfg["aux_coef"] or not (math.isfinite(coef) and coef > 0):
        raise ValueError("expected PPO-only F6 and a positive auxiliary coefficient")
    path = Path(state["path"])
    data = torch.load(path, map_location="cpu", weights_only=True)
    n = len(state["batches"])
    if (data["updates"] != n or data["next_seed"] != cfg["first_offset"] + n * cfg["size"]
            or data["settings"] != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])):
        raise ValueError("inconsistent source state")
    torch.manual_seed(cfg["init_seed"])
    model = RunTransformer(RunEncoder(f6=True), num_value_heads=5, value_logits=True, damage_head=True)
    names = list(dict(model.named_parameters()))
    group, = data["optimizer"]["param_groups"]
    if (names[:-2] != list(data["model"]) or names[-2:] != ["effect_head.weight", "effect_head.bias"]
            or group["params"] != list(range(len(names) - 2))):
        raise ValueError("unexpected parameter order")
    data["model"].update({k: model.state_dict()[k] for k in names[-2:]})
    model.load_state_dict(data["model"])
    group["params"].extend([len(names) - 2, len(names) - 1])
    for settings in (cfg, data["settings"]):
        settings.update(arm="F7", aux_coef=coef)
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "initial.pt"
    state.update(path=str(dest), parent=str(path), fork_round=n, parameters=sum(p.numel() for p in model.parameters()))
    torch.save(data, dest)
    write(out / "state.json", json.dumps(state, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--aux-coef", type=float, required=True)
    args = parser.parse_args()
    migrate(args.source, args.out, args.aux_coef)
