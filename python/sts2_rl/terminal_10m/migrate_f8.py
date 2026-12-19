"""Continue a completed F7 boundary with zero-initialized card and relic projections."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .card_text import install_table
from .curve import write
from .model import RunTransformer
from .observation import RunEncoder


def migrate(source, out, cards, relics):
    state = json.loads((source / "state.json").read_text())
    cfg = state["config"]
    path = Path(state["path"])
    data = torch.load(path, map_location="cpu", weights_only=True)
    n = len(state["batches"])
    if (cfg["arm"] != "F7" or cfg.get("printed_attacks") or not cfg["aux_coef"]
            or data["updates"] != n or data["next_seed"] != cfg["first_offset"] + n * cfg["size"]
            or data["settings"] != dict(cfg, next_target=state["target"], victory_floor=state["victory_floor"])):
        raise ValueError("Expected a consistent F7 checkpoint without printed inputs")
    encoder = RunEncoder(f6=True, f8=True)
    model = RunTransformer(encoder, num_value_heads=5, value_logits=True,
                           damage_head=True, printed_attacks="numeric_v1")
    names = list(dict(model.named_parameters()))
    group, = data["optimizer"]["param_groups"]
    if (names[:-2] != list(data["model"]) or names[-2:] != ["printed.weight", "relic_inputs.weight"]
            or group["params"] != list(range(len(names) - 2))):
        raise ValueError("Unexpected parameter order")
    card_bytes, relic_bytes = cards.read_bytes(), relics.read_bytes()
    install_table(model, encoder, json.loads(card_bytes))
    model.relic_inputs.install(encoder, json.loads(relic_bytes))
    data["model"].update({k: v for k, v in model.state_dict().items()
                          if k.startswith(("printed.", "relic_inputs."))})
    model.load_state_dict(data["model"])
    group["params"].extend([len(names) - 2, len(names) - 1])
    for settings in (cfg, data["settings"]):
        settings.update(arm="F8", printed_attacks="numeric_v1",
                        card_inputs_sha256=hashlib.sha256(card_bytes).hexdigest(),
                        relic_inputs_sha256=hashlib.sha256(relic_bytes).hexdigest())
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "initial.pt"
    state.update(path=str(dest), parent=str(path), fork_round=n, parameters=sum(p.numel() for p in model.parameters()))
    torch.save(data, dest)
    write(out / "state.json", json.dumps(state, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "out", "cards", "relics"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    migrate(args.source, args.out, args.cards, args.relics)
