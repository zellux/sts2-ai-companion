"""Run with e.g. python -m sts2_rl.optim.it13_soft c --data experiments/it13_data/explore --out experiments/it13_macro/soft_c."""
import argparse

import numpy as np

from . import it12_distill


def distribution(data, tau, alpha, adaptive):
    """Convert candidate-order search records to legal-action-order CE targets."""
    cand = data["cand"]
    rows, cols = np.nonzero(cand >= 0)
    actions = cand[rows, cols]
    mask = data["action_mask"]
    if not mask[rows, actions].all() or not (cand >= 0).any(1).all():
        raise ValueError("Missing or illegal candidate")
    temp = tau
    if adaptive:
        # Only marginal SEs were logged. This proxy ignores common-world covariance.
        variance = np.where(cand >= 0, data["se"] ** 2, 0).sum(1) / (cand >= 0).sum(1)
        temp = np.sqrt(tau ** 2 + 2 * variance)[:, None]
    scores = data["q"] / temp
    if alpha:
        scores += alpha * np.log(data["probs"].clip(min=1e-6))
    scores = np.where(cand >= 0, scores, -np.inf)
    weights = np.exp(scores - scores.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    target = np.zeros(mask.shape, dtype=np.float32)
    target[rows, actions] = weights[rows, cols]
    if not np.allclose(target.sum(1), 1):
        raise ValueError("Invalid scores or duplicate candidate indices")
    return target


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("arm", choices=("c", "d", "e"))

    options, argv = parser.parse_known_args()
    arm = options.arm

    def targets(data, args):
        args.tau = 0.005
        args.alpha = 0.1 if arm == "d" else 0.0
        args.adaptive = arm == "e"
        return distribution(data, args.tau, args.alpha, args.adaptive)

    it12_distill.main(stage=f"it13-soft-{arm}", target_fn=targets, extra_keys=("probs",), argv=argv)


if __name__ == "__main__":
    main()
