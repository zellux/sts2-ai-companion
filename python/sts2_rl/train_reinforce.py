"""M2 Stage 1: Hand-written REINFORCE on a fixed small scenario with mask & gradient checks."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from .encoder import CombatEncoder
from .env import STS2CombatEnv
from .eval import evaluate_policy, format_eval_line, save_json
from .model import CandidateActorCritic, TorchPolicyAdapter
from .protocol import ROOT, load_protocol, load_seeds


def verify_mask_and_gradients(encoder: CombatEncoder) -> dict[str, float]:
    """Explicitly check masking invariance, zero probability on padded slots, and gradient sign."""
    torch.manual_seed(0)
    model = CandidateActorCritic(encoder.state_dim, encoder.action_feat_dim, hidden_dim=64, action_hidden_dim=32)

    env = STS2CombatEnv(encounters=["CUBEX_CONSTRUCT_NORMAL"], obs_mode="dict")
    try:
        obs, _ = env.reset(options={"combat_seed": 500, "encounter": "CUBEX_CONSTRUCT_NORMAL"})
    finally:
        env.close()

    s = torch.from_numpy(obs["state"]).unsqueeze(0)
    af = torch.from_numpy(obs["action_feats"]).unsqueeze(0).clone().requires_grad_(True)
    mask = torch.from_numpy(obs["action_mask"].astype(bool)).unsqueeze(0)
    valid_indices = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
    invalid_indices = torch.nonzero(~mask[0], as_tuple=False).squeeze(-1)
    assert len(valid_indices) > 0 and len(invalid_indices) > 0

    # 1. Exact zero probability on masked slots
    logits, value = model(s, af, mask)
    probs = torch.softmax(logits, dim=-1)
    max_invalid_prob = float(probs[0, invalid_indices].max().item())
    assert max_invalid_prob == 0.0, f"masked slot has non-zero prob: {max_invalid_prob}"

    # 2. Mutating padded action_feats has exact 0 effect on valid logits, probs, and value
    af_mut = af.detach().clone()
    af_mut[0, invalid_indices] = 999.0
    logits2, value2 = model(s, af_mut, mask)
    max_valid_logit_diff = float((logits[0, valid_indices] - logits2[0, valid_indices]).abs().max().item())
    value_diff = float((value - value2).abs().max().item())
    assert max_valid_logit_diff == 0.0, f"masked slot leaked into valid logits: {max_valid_logit_diff}"
    assert value_diff == 0.0, f"action_feats leaked into value head: {value_diff}"

    # 3. Zero gradient into padded action_feats & zero gradient into value_head from policy loss
    taken = valid_indices[0].unsqueeze(0)
    dist = Categorical(logits=logits)
    loss = -dist.log_prob(taken).mean()
    loss.backward()
    max_invalid_grad = float(af.grad[0, invalid_indices].abs().max().item())
    assert max_invalid_grad == 0.0, f"non-zero grad into masked slots: {max_invalid_grad}"
    max_value_head_grad = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0
        for p in model.value_head.parameters()
    )
    assert max_value_head_grad == 0.0, f"policy loss leaked into value_head: {max_value_head_grad}"

    # 4. Gradient direction check: positive advantage increases log_prob; negative decreases it
    model.zero_grad()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    with torch.no_grad():
        lp_before = Categorical(logits=model(s, af.detach(), mask)[0]).log_prob(taken).item()
    logits_pos, _ = model(s, af.detach(), mask)
    loss_pos = -(1.0 * Categorical(logits=logits_pos).log_prob(taken)).mean()
    opt.zero_grad()
    loss_pos.backward()
    opt.step()
    with torch.no_grad():
        lp_after_pos = Categorical(logits=model(s, af.detach(), mask)[0]).log_prob(taken).item()
    assert lp_after_pos > lp_before, f"positive return did not increase log_prob: {lp_before} -> {lp_after_pos}"

    logits_neg, _ = model(s, af.detach(), mask)
    loss_neg = -(-1.0 * Categorical(logits=logits_neg).log_prob(taken)).mean()
    opt.zero_grad()
    loss_neg.backward()
    opt.step()
    with torch.no_grad():
        lp_after_neg = Categorical(logits=model(s, af.detach(), mask)[0]).log_prob(taken).item()
    assert lp_after_neg < lp_after_pos, f"negative return did not decrease log_prob: {lp_after_pos} -> {lp_after_neg}"

    return {
        "max_invalid_prob": max_invalid_prob,
        "max_valid_logit_diff_under_padding_mutation": max_valid_logit_diff,
        "value_diff_under_padding_mutation": value_diff,
        "max_invalid_grad": max_invalid_grad,
        "max_value_head_grad_from_policy": max_value_head_grad,
        "log_prob_before": lp_before,
        "log_prob_after_pos_step": lp_after_pos,
        "log_prob_after_neg_step": lp_after_neg,
    }


def train_reinforce(
    episodes: int = 800,
    batch_episodes: int = 16,
    lr: float = 3e-3,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    seed: int = 0,
    out_dir: Path | None = None,
) -> dict:
    protocol = load_protocol()
    seeds_data = load_seeds()
    encoder = CombatEncoder(protocol)
    out_dir = out_dir or (ROOT / "experiments" / "m2_reinforce_sanity")
    out_dir.mkdir(parents=True, exist_ok=True)

    checks = verify_mask_and_gradients(encoder)
    print("Mask & gradient checks PASSED:", json.dumps(checks, indent=2))

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CandidateActorCritic(
        encoder.state_dim, encoder.action_feat_dim, hidden_dim=64, action_hidden_dim=32
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    env = STS2CombatEnv(
        encounters=["CUBEX_CONSTRUCT_NORMAL"],
        seed_min=10000,
        seed_max=500000,
        reward_mode="sparse",
        obs_mode="dict",
        protocol=protocol,
        rng_seed=seed,
    )

    t0 = time.perf_counter()
    running_baseline = 0.0
    baseline_alpha = 0.05
    history = []
    total_steps = 0
    ep = 0

    try:
        while ep < episodes:
            batch_log_probs = []
            batch_entropies = []
            batch_returns = []
            batch_wins = 0

            for _ in range(batch_episodes):
                obs, _ = env.reset()
                ep_log_probs = []
                ep_entropies = []
                ep_rewards = []
                terminated = False
                truncated = False
                while not (terminated or truncated):
                    s_t = torch.from_numpy(obs["state"]).unsqueeze(0)
                    af_t = torch.from_numpy(obs["action_feats"]).unsqueeze(0)
                    m_t = torch.from_numpy(obs["action_mask"].astype(bool)).unsqueeze(0)
                    logits, _ = model(s_t, af_t, m_t)
                    dist = Categorical(logits=logits)
                    act = dist.sample()
                    ep_log_probs.append(dist.log_prob(act).squeeze(0))
                    ep_entropies.append(dist.entropy().squeeze(0))
                    obs, rew, terminated, truncated, info = env.step(int(act.item()))
                    ep_rewards.append(rew)
                    total_steps += 1

                ep += 1
                if info["episode_summary"]["won"]:
                    batch_wins += 1

                # Discounted return-to-go G_t
                g = 0.0
                rets = []
                for r in reversed(ep_rewards):
                    g = r + gamma * g
                    rets.append(g)
                rets.reverse()

                ep_ret = rets[0]
                running_baseline = (1.0 - baseline_alpha) * running_baseline + baseline_alpha * ep_ret

                batch_log_probs.extend(ep_log_probs)
                batch_entropies.extend(ep_entropies)
                batch_returns.extend([r - running_baseline for r in rets])

            adv_t = torch.tensor(batch_returns, dtype=torch.float32)
            if len(adv_t) > 1:
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
            lp_t = torch.stack(batch_log_probs)
            ent_t = torch.stack(batch_entropies)

            loss = -(lp_t * adv_t).mean() - entropy_coef * ent_t.mean()
            optimizer.zero_grad()
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

            if ep % (batch_episodes * 5) == 0 or ep >= episodes:
                win_pct = 100.0 * batch_wins / batch_episodes
                rec = {
                    "episode": ep,
                    "total_steps": total_steps,
                    "batch_win_rate": batch_wins / batch_episodes,
                    "entropy": float(ent_t.mean().item()),
                    "loss": float(loss.item()),
                    "grad_norm": grad_norm,
                    "elapsed_s": time.perf_counter() - t0,
                }
                history.append(rec)
                print(
                    f"REINFORCE ep={ep:4d} steps={total_steps:6d} "
                    f"batch_win={win_pct:5.1f}% ent={rec['entropy']:.3f} grad={grad_norm:.3f}"
                )
    finally:
        env.close()

    eval_summary = evaluate_policy(
        TorchPolicyAdapter(model, name=f"reinforce_seed{seed}", deterministic=True),
        "sanity_small",
        workers=4,
        seeds_data=seeds_data,
        protocol=protocol,
    )
    print(format_eval_line(eval_summary))

    report = {
        "checks": checks,
        "config": {
            "episodes": episodes,
            "batch_episodes": batch_episodes,
            "lr": lr,
            "gamma": gamma,
            "entropy_coef": entropy_coef,
            "seed": seed,
        },
        "history": history,
        "eval_sanity_small": eval_summary.to_dict(include_episodes=False),
    }
    save_json(report, out_dir / "reinforce_report.json")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train_reinforce(episodes=args.episodes, seed=args.seed)


if __name__ == "__main__":
    main()
