"""Fork F9 with a random numeric projection matched to the Strike action ID."""
import argparse
import json
from pathlib import Path

import torch

from .model import RunTransformer
from .observation import RunEncoder
from .curve import write


def reset_projection(data):
    cfg = data["settings"]
    if cfg["arm"] != "F9":
        raise ValueError("Expected F9")
    encoder = RunEncoder(f6=True, f8=True, remember_run=True, card_instances=True)
    model = RunTransformer(encoder, num_value_heads=cfg["num_value_heads"], value_logits=True,
                           damage_head=True, printed_attacks=cfg["printed_attacks"])
    model.load_state_dict(data["model"])
    names = list(dict(model.named_parameters()))
    group, = data["optimizer"]["param_groups"]
    parameters = set(names)
    if group["params"] != list(range(len(names))) or names != [k for k in data["model"] if k in parameters]:
        raise ValueError("Unexpected optimizer parameter order")
    index = names.index("printed.weight")
    data["optimizer"]["state"].pop(index)

    # A single global scale preserves relative feature magnitudes across cards.
    strike = encoder.combat.protocol.card_to_idx["StrikeIronclad"]
    width = encoder.groups["action"][0]
    weights = data["model"]
    embedding = weights["embeddings.card.weight"][strike]
    target = (weights["projections.action.weight"][:, width:width + embedding.numel()] @ embedding).norm()
    features = weights["printed.table"][strike, 0]
    matrix = weights["printed.weight"]
    before = (matrix @ features).norm()
    matrix.normal_(generator=torch.Generator().manual_seed(cfg["init_seed"]))
    matrix.mul_(target / (matrix @ features).norm())
    if not torch.isfinite(matrix).all() or target <= 0:
        raise ValueError("Invalid projection")
    return dict(seed=cfg["init_seed"], strike_id=float(target), before=float(before),
                after=float((matrix @ features).norm()))


def migrate(source: Path, out: Path):
    state = json.loads((source / "state.json").read_text())
    cfg = state["config"]
    path = Path(state["path"])
    data = torch.load(path, map_location="cpu", weights_only=True)
    n = len(state["batches"])
    if (data["updates"] != n or data["next_seed"] != cfg["first_offset"] + n * cfg["size"]
            or data["settings"] != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])):
        raise ValueError("Expected a consistent F9 checkpoint")
    state["projection_reset"] = reset_projection(data)
    for settings in (cfg, data["settings"]):
        settings["arm"] = "F10"
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "initial.pt"
    state.update(path=str(dest), parent=str(path), fork_round=n)
    torch.save(data, dest)
    write(out / "state.json", json.dumps(state, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    migrate(args.source, args.out)
