"""Run once in an isolated copy of the F9 exploration trainer, beside f9_explore36."""
import hashlib
import json
from pathlib import Path
import shutil

import torch

source = Path("../f9_explore36/boost")
out = Path("boost")
parent = source / "tier-800.pt"
digest = hashlib.sha256(parent.read_bytes()).hexdigest()
if digest != "7e761e3cdbd07f66a775fe12d0940c55b8dc0a2af6dde2de6cf38d18127221d5":
    raise ValueError("unexpected F9 R800 checkpoint")

state = json.loads((source / "state.json").read_text())
payload = torch.load(parent, map_location="cpu", weights_only=True)
settings = payload["settings"]
cfg = state["config"]
history = state["batches"][:800]
if (payload["updates"] != 800 or payload["input_version"] != 5
        or payload["next_seed"] != 539136 + 800 * 512
        or cfg["gamma"] != 0.996 or cfg["gae_lambda"] != 0.95
        or cfg["num_value_heads"] != 5 or cfg["input_version"] != 5
        or settings != dict(cfg, next_target=history[-1]["next_target"],
                            victory_floor=settings["victory_floor"])
        or history[-1]["next_lr"] != payload["optimizer"]["param_groups"][0]["lr"]
        or [row["round"] for row in history] != list(range(1, 801))):
    raise ValueError("parent history or configuration mismatch")

# Keep absolute round numbers for the seed cursor, LR and exploration schedules.
out.mkdir()
for step in range(751, 801):
    shutil.copyfile(source / f"traffic-{step}.json", out / f"traffic-{step}.json")
cfg["gamma"] = settings["gamma"] = 1.0
path = out / "initial.pt"
state.update(batches=history, target=settings["next_target"], path=str(path),
             victory_floor=settings["victory_floor"],
             gamma_fork=dict(parent=str(parent), sha256=digest, first_round=801,
                             previous_gamma=0.996))
torch.save(payload, path)
(out / "state.json").write_text(json.dumps(state, allow_nan=False))
print(state["gamma_fork"], payload["next_seed"])
