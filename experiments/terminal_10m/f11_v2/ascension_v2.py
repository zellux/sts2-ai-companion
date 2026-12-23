"""F11 v2 extension: public double-boss state, high-ascension focus, 6-head milestones."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re

import numpy as np
import torch

from .curriculum import ARRIVE_ACT2, ARRIVE_ACT3, BOSS_ACT1, BOSS_ACT2, VICTORY
from .observation import RunEncoder, Tokens

PASS_ACT3_BOSS1 = -103
MILESTONE_GOALS_V2 = (BOSS_ACT1, ARRIVE_ACT2, BOSS_ACT2, ARRIVE_ACT3, PASS_ACT3_BOSS1, VICTORY)
MILESTONE_NAMES_V2 = ("boss_act1", "arrive_act2", "boss_act2", "arrive_act3", "pass_act3_boss1", "victory")

# High-ascension focus for 512 games: A10 300 (58.6%), A9 128 (25.0%), A8 36 (7.0%),
# A0-A7 6 each (48 total, 9.4% anti-forgetting anchor; every level stays non-empty).
BASE_QUOTAS = (6, 6, 6, 6, 6, 6, 6, 6, 36, 128, 300)
assert sum(BASE_QUOTAS) == 512

V1_RUN_EXTRA = 10
V2_DOUBLE_BOSS_EXTRA = 2
V2_RUN_EXTRA = V1_RUN_EXTRA + V2_DOUBLE_BOSS_EXTRA


def check(state: dict, expected: int) -> None:
    level = state.get("ascension")
    if type(level) is not int or not 0 <= level <= 10 or level != expected:
        raise ValueError(f"invalid ascension {level!r}, expected {expected}")
    has_second = state.get("has_second_boss")
    on_second = state.get("on_second_boss")
    visited = state.get("boss_encounters_visited")
    if type(has_second) is not bool or type(on_second) is not bool:
        raise ValueError(f"missing or invalid double-boss flags: {has_second!r}, {on_second!r}")
    if type(visited) is not int or visited < 0:
        raise ValueError(f"invalid boss_encounters_visited: {visited!r}")
    phase = state.get("phase")
    if phase not in ("game_over", "victory", "unsupported", "stopped"):
        expected_second = level >= 10 and state.get("act_index") == 2
        if has_second != expected_second:
            raise ValueError(
                f"has_second_boss={has_second} disagrees with ascension={level}, act={state.get('act_index')}"
            )
        if on_second and not has_second:
            raise ValueError("on_second_boss set without has_second_boss")
        if on_second and visited < 2:
            raise ValueError(f"on_second_boss with boss_encounters_visited={visited}")


def append_v2(
    obs: dict,
    level: int,
    *,
    double_boss_ahead: bool = False,
    on_second_boss: bool = False,
) -> dict:
    run = obs["run"]
    bits = np.empty((1, V2_RUN_EXTRA), dtype=np.float32)
    bits[0, :V1_RUN_EXTRA] = (np.arange(V1_RUN_EXTRA) < level).astype(np.float32)
    bits[0, V1_RUN_EXTRA] = float(double_boss_ahead)
    bits[0, V1_RUN_EXTRA + 1] = float(on_second_boss)
    obs["run"] = Tokens(np.concatenate((run.features, bits), axis=1), run.ids)
    return obs


class AscensionV2Encoder(RunEncoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.v5:
            raise ValueError("F11 v2 requires v5")
        width, ids = self.groups["run"]
        if ids:
            raise ValueError("unexpected run IDs")
        self.groups["run"] = width + V2_RUN_EXTRA, ids
        self.inputs.version = 8

    def encode(self, state: dict) -> dict:
        level = state.get("ascension")
        check(state, level)
        has_second = state["has_second_boss"]
        on_second = state["on_second_boss"]
        return append_v2(
            super().encode(state),
            level,
            double_boss_ahead=bool(has_second and not on_second),
            on_second_boss=bool(on_second),
        )


def assign(seeds: list[str], history: list[dict] | None = None) -> dict[str, int]:
    """Fixed high-ascension quotas (A10 58.6%, A9 25.0%, A8 7.0%, A0-A7 9.4%) with seeded shuffle."""
    del history  # Fixed mixture avoids starving low-win-rate A10 and keeps curves comparable.
    total = len(seeds)
    if total < 11:
        raise ValueError(f"need at least 11 seeds to cover A0..A10, got {total}")
    if total == 512:
        counts = list(BASE_QUOTAS)
    else:
        weights = [q / 512.0 for q in BASE_QUOTAS]
        rem = total - 11
        quotas = [1.0 + rem * w for w in weights]
        counts = [int(q) for q in quotas]
        for a in sorted(range(11), key=lambda i: counts[i] - quotas[i])[: total - sum(counts)]:
            counts[a] += 1
    levels = [a for a, count in enumerate(counts) for _ in range(count)]
    random.Random("F11v2:" + seeds[0]).shuffle(levels)
    return dict(zip(seeds, levels, strict=True))


def bucket(level: int) -> int:
    """Normalization bucket for per-difficulty PPO advantage standardization."""
    if level <= 7:
        return 0
    if level == 8:
        return 1
    if level == 9:
        return 2
    if level == 10:
        return 3
    raise ValueError(f"invalid ascension level {level}")


def milestone_weights_v2(batches: list[dict], victory_min_weight: float = 0.60) -> list[float]:
    """Six-head adaptive weights with a strong Victory floor (default 0.60)."""
    if not 0.0 <= victory_min_weight < 1.0:
        raise ValueError("victory_min_weight must be in [0, 1)")
    raw = []
    specs = (
        ("boss_passes", 0),
        ("boss_arrivals", 1),
        ("boss_passes", 1),
        ("boss_arrivals", 2),
        ("boss1_passes", None),
        ("wins", None),
    )
    for key, idx in specs:
        rates = [
            ((b[key][idx] if idx is not None else b[key]) + 1) / (b["size"] + 2)
            for b in batches[-10:]
            if key in b
        ]
        recent = rates[-5:] or [0.5]
        p = sum(recent) / len(recent)
        earlier = rates[:-5]
        decline = max(0.0, sum(earlier) / len(earlier) - p) if earlier else 0.0
        raw.append(math.sqrt(p * (1.0 - p)) + decline)
    total = sum(raw)
    weights = [w / total for w in raw]
    if victory_min_weight > 0.0 and weights[-1] < victory_min_weight:
        other_sum = sum(weights[:-1])
        scale = (1.0 - victory_min_weight) / other_sum if other_sum > 0 else 0.0
        weights = [w * scale for w in weights[:-1]] + [victory_min_weight]
    return weights


def _expand_value_tensor(tensor: torch.Tensor, *, zero_new: bool) -> torch.Tensor:
    """Map 5-head [b1, a2, b2, a3, vic] -> 6-head [b1, a2, b2, a3, pass_b1, vic]."""
    if tensor.shape[0] != 5:
        raise ValueError(f"expected 5-head value tensor, got shape {tuple(tensor.shape)}")
    new_row = torch.zeros_like(tensor[4:5]) if zero_new else tensor[4:5].clone()
    return torch.cat((tensor[:4], new_row, tensor[4:5]), dim=0)


def widen_v1_to_v2(payload: dict, model) -> None:
    """Losslessly migrate an F11 v1 (v7, 5-head) checkpoint to F11 v2 (v8, 6-head)."""
    saved = payload["settings"]
    if payload.get("input_version") != 7 or saved.get("input_version") != 7:
        raise ValueError(f"expected F11 v1 input_version=7, got {payload.get('input_version')}")
    if saved.get("experiment") != "F11" or saved.get("num_value_heads") != 5:
        raise ValueError(
            f"expected F11 5-head parent, got experiment={saved.get('experiment')!r}, "
            f"num_value_heads={saved.get('num_value_heads')!r}"
        )

    (group,) = payload["optimizer"]["param_groups"]
    indices = dict(zip(dict(model.named_parameters()), group["params"], strict=True))

    # 1. Pad 2 zero columns onto projections.run.weight and its AdamW moments.
    run_name = "projections.run.weight"
    run_moments = payload["optimizer"]["state"][indices[run_name]]
    expected_old_run = model.projections["run"].weight[:, :-V2_DOUBLE_BOSS_EXTRA].shape
    for container, key in [(payload["model"], run_name), (run_moments, "exp_avg"), (run_moments, "exp_avg_sq")]:
        x = container[key]
        if x.shape != expected_old_run:
            raise ValueError(f"run projection mismatch for {key}: {tuple(x.shape)} vs {tuple(expected_old_run)}")
        container[key] = torch.nn.functional.pad(x, (0, V2_DOUBLE_BOSS_EXTRA))

    # 2. Expand value_head (weight & bias) from 5 -> 6 heads, keeping victory at index 5 (-1).
    #    Row 4 (pass_act3_boss1) warm-starts from old victory weights with zeroed AdamW moments.
    for param_name in ("value_head.weight", "value_head.bias"):
        moments = payload["optimizer"]["state"][indices[param_name]]
        payload["model"][param_name] = _expand_value_tensor(payload["model"][param_name], zero_new=False)
        for key in ("exp_avg", "exp_avg_sq"):
            moments[key] = _expand_value_tensor(moments[key], zero_new=True)

    payload["input_version"] = 8
    saved["input_version"] = 8
    saved["num_value_heads"] = 6


def latest_v1_checkpoint(boost_dir: Path) -> Path:
    """Return the highest-round saved F11 v1 tier-*.pt checkpoint inside boost_dir."""
    candidates = []
    for path in boost_dir.glob("tier-*.pt"):
        m = re.fullmatch(r"tier-(\d+)\.pt", path.name)
        if m:
            candidates.append((int(m.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"no tier-*.pt checkpoints found in {boost_dir}")
    candidates.sort()
    return candidates[-1][1]


def parent_controller_window(initial: Path, updates: int, lr_window: int, expected_lr: float) -> list[dict]:
    """Extract the parent F11 v1 LR controller window from sibling state.json."""
    state = json.loads(initial.with_name("state.json").read_text())
    history = state["batches"][:updates]
    if len(history) != updates or not history or history[-1]["round"] != updates:
        raise ValueError(f"incomplete parent history for round {updates}")
    if history[-1]["next_lr"] != expected_lr:
        raise ValueError(f"parent LR mismatch: state={history[-1]['next_lr']} vs ckpt={expected_lr}")
    return history[-lr_window:]
