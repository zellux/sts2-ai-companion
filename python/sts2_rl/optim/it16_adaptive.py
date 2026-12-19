"""Iteration 16, arm C: control the next PPO round using completed F8 rounds."""
from statistics import median


def configure(cfg):
    cfg.update(arm="F8", learning_rate=4e-6, lr_min=1e-6, lr_max=8e-6,
               lr_window=5, kl_interval=16, kl_probe_size=2048)


def validate_parent(cursor, updates, saved, cfg):
    if (saved["arm"] != "F7" or cursor != cfg["first_offset"]
            or cursor != saved["first_offset"] + updates * saved["size"]
            or any(saved[key] != cfg[key] for key in (
                "seed_prefix", "input_version", "vocabulary_sha256", "num_value_heads",
                "gamma", "gae_lambda", "victory_min_weight", "entropy_coef",
                "value_coef", "vf_clip", "target_kl", "epochs", "size"))):
        raise ValueError("F8 requires a matching F7 v3 parent and continuous seed stream")


def adjust(optimizer, cfg, history, metrics):
    """Store the pending window length and next LR alongside the round metrics."""
    lr = optimizer.param_groups[0]["lr"]
    if lr != (history[-1]["next_lr"] if history else cfg["learning_rate"]):
        raise ValueError("AdamW learning rate disagrees with F8 history")
    pending = history[-1]["lr_pending"] if history else 0
    usage = metrics["optimized_transitions"] / metrics["transitions"]
    factor = 1.0
    if metrics["policy_kl"] > 0.015:
        factor, pending = 0.80, 0
    elif pending + 1 == cfg["lr_window"]:
        window = history[-pending:]
        coverage = median([r["sample_usage"] for r in window] + [usage])
        kl = median([r["policy_kl"] for r in window] + [metrics["policy_kl"]])
        if coverage < 0.40:
            factor = 0.85
        elif coverage < 0.70:
            factor = 0.95
        elif coverage >= 0.95 and kl < 0.007:
            factor = 1.10
        pending = 0
    else:
        pending += 1
    next_lr = min(cfg["lr_max"], max(cfg["lr_min"], lr * factor))
    for group in optimizer.param_groups:
        group["lr"] = next_lr
    metrics.update(learning_rate=lr, next_lr=next_lr, sample_usage=usage, lr_pending=pending)
