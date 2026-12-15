"""Generate Stage 2 protocol/seeds, verify SetCandidateActorCritic invariances, and run baselines."""
from __future__ import annotations

import json
import numpy as np
import torch
from torch.distributions import Categorical

from ..protocol import ROOT
from .baselines import Stage2HeuristicPolicy, Stage2RandomPolicy
from .encoder import Stage2Encoder
from .env import Stage2CombatEnv
from .eval import compare_stage2_paired, evaluate_stage2, format_stage2_line, save_json
from .model import SetCandidateActorCritic
from .protocol import (
    STAGE2_PROTOCOL_PATH,
    STAGE2_SEEDS_PATH,
    generate_stage2_protocol,
    load_stage2_protocol,
    load_stage2_seeds,
)


def verify_stage2_model(protocol) -> dict[str, float]:
    torch.manual_seed(0)
    enc = Stage2Encoder(protocol)
    model = SetCandidateActorCritic(enc.tensor_spec())
    n_params = sum(p.numel() for p in model.parameters())

    seeds = load_stage2_seeds()
    env = Stage2CombatEnv(protocol=protocol)
    try:
        obs, _ = env.reset(case=seeds["dev"][0])
    finally:
        env.close()

    obs_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
    obs_t["action_feats"] = obs_t["action_feats"].clone().requires_grad_(True)
    mask = obs_t["action_mask"][0]
    valid = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    invalid = torch.nonzero(~mask, as_tuple=False).squeeze(-1)

    logits, value = model.forward_dict(obs_t)
    probs = torch.softmax(logits, dim=-1)
    max_inv_prob = float(probs[0, invalid].max().item())
    assert max_inv_prob == 0.0, f"invalid slot prob={max_inv_prob}"

    # Mutate all padded action slots -> must have exact 0 effect on valid logits & value
    obs_mut = {k: v.detach().clone() for k, v in obs_t.items()}
    obs_mut["action_feats"][0, invalid] = 777.0
    obs_mut["action_card_ids"][0, invalid] = 3
    obs_mut["action_potion_ids"][0, invalid] = 2
    logits2, value2 = model.forward_dict(obs_mut)
    logit_diff = float((logits[0, valid] - logits2[0, valid]).abs().max().item())
    val_diff = float((value - value2).abs().max().item())
    assert logit_diff == 0.0, f"padding leaked into valid logits: {logit_diff}"
    assert val_diff == 0.0, f"action mutated value: {val_diff}"

    # Permute relics & hand -> DeepSets invariance check
    obs_perm = {k: v.detach().clone() for k, v in obs_t.items()}
    obs_perm["relic_ids"] = torch.flip(obs_perm["relic_ids"], dims=[1])
    obs_perm["hand_card_ids"] = torch.flip(obs_perm["hand_card_ids"], dims=[1])
    obs_perm["hand_feats"] = torch.flip(obs_perm["hand_feats"], dims=[1])
    obs_perm["hand_mask"] = torch.flip(obs_perm["hand_mask"], dims=[1])
    _, value_perm = model.forward_dict(obs_perm)
    perm_val_diff = float((value - value_perm).abs().max().item())
    assert perm_val_diff < 1e-5, f"DeepSets not permutation-invariant: {perm_val_diff}"

    # Zero grad into invalid action slots & value_head from policy loss
    loss = -Categorical(logits=logits).log_prob(valid[0].unsqueeze(0)).mean()
    loss.backward()
    max_inv_grad = float(obs_t["action_feats"].grad[0, invalid].abs().max().item())
    assert max_inv_grad == 0.0, f"grad leaked into masked action slots: {max_inv_grad}"
    max_vh_grad = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0
        for p in model.value_head.parameters()
    )
    assert max_vh_grad == 0.0, f"policy grad leaked into value_head: {max_vh_grad}"

    return {
        "num_parameters": n_params,
        "max_invalid_prob": max_inv_prob,
        "max_valid_logit_diff_under_padding_mutation": logit_diff,
        "value_diff_under_padding_mutation": val_diff,
        "value_diff_under_set_permutation": perm_val_diff,
        "max_invalid_grad": max_inv_grad,
        "max_value_head_grad_from_policy": max_vh_grad,
    }


def main() -> None:
    if not STAGE2_PROTOCOL_PATH.exists():
        generate_stage2_protocol(STAGE2_PROTOCOL_PATH)
        print(f"Generated {STAGE2_PROTOCOL_PATH}")
    protocol = load_stage2_protocol(STAGE2_PROTOCOL_PATH)
    seeds = load_stage2_seeds(STAGE2_SEEDS_PATH)
    print(f"Loaded Stage 2 seeds ({STAGE2_SEEDS_PATH}): dev={len(seeds['dev'])}, test={len(seeds['test'])}, unseen={len(seeds['unseen_encounters'])}")

    checks = verify_stage2_model(protocol)
    print("SetCandidateActorCritic checks PASSED:", json.dumps(checks, indent=2))

    out_dir = ROOT / "experiments" / "stage2_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(checks, out_dir / "model_checks.json")

    policies = [Stage2RandomPolicy(), Stage2HeuristicPolicy()]
    for split in ("dev", "test", "unseen_encounters"):
        res_map = {}
        for pol in policies:
            s = evaluate_stage2(pol, split, workers=8, seeds_data=seeds, protocol=protocol)
            res_map[pol.name] = s
            print(format_stage2_line(s))
            save_json(s.to_dict(), out_dir / f"{pol.name}_{split}.json")
        comp = compare_stage2_paired(res_map["stage2_heuristic"], res_map["stage2_random"])
        save_json(comp, out_dir / f"paired_heuristic_vs_random_{split}.json")
        wd = comp["paired_win_rate_diff"]
        print(
            f"  -> heuristic vs random ({split}): "
            f"Δwin={wd['mean']*100:+.1f}% [{wd['ci95_low']*100:+.1f}%, {wd['ci95_high']*100:+.1f}%]"
        )


if __name__ == "__main__":
    main()
