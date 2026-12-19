"""Iteration 17: F9 adds a second victory trace to F8 PPO."""
import json

import numpy as np


def configure(cfg):
    if cfg["gae_lambda"] != 0.95 or cfg["gamma"] != 0.996:
        raise ValueError("F9 requires the F8 short trace and discount")
    cfg.update(arm="F9", victory_long_lambda=0.995, victory_long_weight=0.25)


def controller_history(initial, cursor, updates, saved, cfg, optimizer):
    """Carry enough F8 rows to finish its pending five-round LR window."""
    changed = {"arm", "initial_path", "initial_sha256", "first_offset",
               "victory_long_lambda", "victory_long_weight"}
    if (saved.get("arm") != "F8" or updates < 1 or cursor != cfg["first_offset"]
            or cursor != saved["first_offset"] + updates * saved["size"]
            or any(saved.get(k) != v for k, v in cfg.items() if k not in changed)):
        raise ValueError("F9 requires matching F8 settings and the next seed")
    rows = json.loads(initial.with_name("state.json").read_text())["batches"]
    start = max(0, updates - cfg["lr_window"])
    window = rows[start:updates]
    if ([r["round"] for r in window] != list(range(start + 1, updates + 1))
            or any(g["lr"] != window[-1]["next_lr"] for g in optimizer.param_groups)):
        raise ValueError("F8 controller history disagrees with checkpoint")
    return [{k: r[k] for k in ("lr_pending", "next_lr", "sample_usage", "policy_kl")}
            for r in window]


def mix_victory(short, long, weight):
    """Inputs contain only valid victory decisions across the entire rollout."""
    def standardize(x):
        std = float(x.std())
        return ((x - x.mean()) / std if std > 1e-8 else np.zeros_like(x)), std

    s, sd = standardize(short)
    l, ld = standardize(long)
    # update_multihead standardizes the mixture again before milestone weighting.
    return (1 - weight) * s + weight * l, dict(
        victory_short_std=sd, victory_long_std=ld,
        victory_sign_disagreement=float(np.mean(s * l < 0)),
    )
