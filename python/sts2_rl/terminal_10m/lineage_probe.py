"""Score paired Act 1 observation edits on frozen checkpoints, without sampling actions.

Run from the project root with PYTHONPATH=python. Pass the directory of raw
behavior_collect JSONL files produced on FBEHAV0..255 as the positional argument.
Only the R1220 trajectories are replayed. Edited observations never go to the engine.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from combat import Combat
from . import checkpoint
from .model import RunTransformer
from .observation import RunEncoder, collate


ANCESTORS = {
    "F": ("curriculum", 95),
    "F2": ("curriculum_boss", 74),
    "F2b": ("curriculum_boss512", 86),
    "F3a": ("curriculum_boss2", 20),
    "F3": ("curriculum_boss2", 35),  # side branch
    "F4": ("mixed", 131),
}
ROUNDS = (100, 300, 500, 580, 600, 700, 960, 1100, 1220, 1300, 1400, 1500, 1600, 1700, 1757)


def variants(state, seen):
    """Use the first eligible decision per map for each contrast."""
    actions = state.get("actions", [])
    if state["phase"] == "rest_site" and "heal" not in seen:
        if len(actions) != 2 or {a.get("kind") for a in actions} != {"HEAL", "SMITH"}:
            return
        seen.add("heal")
        idx = [i for i, a in enumerate(actions) if a["kind"] == "HEAL"]
        for hp in (45, 70, 85):
            for floor in (7, 16):
                edited = dict(state, hp=round(state["max_hp"] * hp / 100),
                              total_floor=floor, act_floor=floor)
                yield f"heal{hp}_f{floor}", idx, edited
    if state["phase"] == "map" and all(a["type"] == "choose_node" for a in actions):
        types = [a["point_type"] for a in actions]
        for kind, field, levels in [("Shop", "gold", (25, 300)), ("Elite", "hp", (35, 95))]:
            if kind not in types or len(set(types)) < 2 or kind in seen:
                continue
            seen.add(kind)
            idx = [i for i, t in enumerate(types) if t == kind]
            for level in levels:
                edited = dict(state)
                edited[field] = level if field == "gold" else round(state["max_hp"] * level / 100)
                yield f"{kind}{level}", idx, edited


def observations(root, encoder):
    maps = set()
    with Combat() as engine:
        for path in sorted(root.glob("*.jsonl")):
            with path.open() as stream:
                for line in stream:
                    (stage, key), end, _, log = json.loads(line)
                    if stage != "R1220":
                        continue
                    if key in maps or log[0][0] != "actions":
                        raise ValueError(key)
                    maps.add(key)
                    state = engine.run_reset(key)
                    seen = set()
                    for action in log[0][1]:
                        if state["act_index"] == 0:
                            for name, indices, edited in variants(state, seen):
                                yield key, name, indices, encoder.encode(edited)
                        state = engine.run_step(action)
                    if state["phase"] != end:
                        raise ValueError(f"Replay mismatch on {key}")
    if maps != {f"FBEHAV{i}" for i in range(256)}:
        raise ValueError("Expected the complete R1220 panel")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("target"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    encoder = RunEncoder()
    rows = list(observations(args.logs, encoder))
    stages = {**ANCESTORS, **{f"R{r}": ("f5", r) for r in ROUNDS}}
    report = {}
    for label, (folder, n) in stages.items():
        model = RunTransformer(encoder, num_value_heads=5 if folder == "f5" else 1).eval()
        checkpoint.load_weights(args.weights / f"terminal_10m_{folder}/tier-{n:03}.pt", model)
        scores = defaultdict(list)
        for start in range(0, len(rows), 96):
            batch = rows[start:start + 96]
            obs = collate([x[3] for x in batch], torch.device("cpu"))
            probs = model(obs)[0].probs.tolist()
            for (_, name, indices, _), p in zip(batch, probs, strict=True):
                scores[name].append(sum(p[i] for i in indices))
        report[label] = {k: [len(v), round(100 * sum(v) / len(v), 3)] for k, v in scores.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
