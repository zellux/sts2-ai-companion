"""Structured Embedding + DeepSets + Cross-Candidate Actor-Critic for out-of-combat Macro RL."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..stage4.protocol import MACRO_OBS_KEYS, MacroEncoder

MASK_FILL = -1e9


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant masked mean + max pooling over [B, N, D] -> [B, 2D]."""
    m = mask.unsqueeze(-1).float()
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_p = (x * m).sum(dim=1) / denom
    neg_inf = torch.full_like(x, -1e9)
    max_p = torch.where(mask.unsqueeze(-1), x, neg_inf).max(dim=1).values
    has_any = mask.any(dim=1, keepdim=True)
    max_p = torch.where(has_any, max_p, torch.zeros_like(max_p))
    return torch.cat([mean_p, max_p], dim=-1)


class MacroCandidateActorCritic(nn.Module):
    """Variable-candidate macro decision network for Neow, Map, Rewards, Rest, Shop & Events."""

    def __init__(
        self,
        spec: dict[str, int],
        state_hidden: int = 192,
        cand_hidden: int = 96,
    ):
        super().__init__()
        self.spec = dict(spec)
        self.card_emb = nn.Embedding(spec["num_cards"], 24, padding_idx=0)
        self.relic_emb = nn.Embedding(spec["num_relics"], 24, padding_idx=0)
        self.potion_emb = nn.Embedding(spec["num_potions"], 16, padding_idx=0)

        self.relic_proj = nn.Sequential(_ortho_init(nn.Linear(24, 32)), nn.SiLU())
        self.potion_proj = nn.Sequential(_ortho_init(nn.Linear(16, 24)), nn.SiLU())

        fused_in = spec["state_dim"] + 64 + 48
        self.state_enc = nn.Sequential(
            _ortho_init(nn.Linear(fused_in, state_hidden)),
            nn.LayerNorm(state_hidden),
            nn.SiLU(),
            _ortho_init(nn.Linear(state_hidden, state_hidden)),
            nn.LayerNorm(state_hidden),
            nn.SiLU(),
        )
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(state_hidden, 96)),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, 1), gain=1.0),
        )

        cand_in = spec["action_feat_dim"] + 24 + 24 + 16
        self.cand_enc = nn.Sequential(
            _ortho_init(nn.Linear(cand_in, cand_hidden)),
            nn.LayerNorm(cand_hidden),
            nn.SiLU(),
        )
        # Score each candidate conditioned on run state + candidate + screen-level candidate context
        scorer_in = state_hidden + cand_hidden + 2 * cand_hidden
        self.scorer = nn.Sequential(
            _ortho_init(nn.Linear(scorer_in, 128)),
            nn.SiLU(),
            _ortho_init(nn.Linear(128, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.01),
        )

    def forward(
        self,
        state_vec: torch.Tensor,
        relic_ids: torch.Tensor,
        potion_ids: torch.Tensor,
        action_card_ids: torch.Tensor,
        action_relic_ids: torch.Tensor,
        action_potion_ids: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_mask = relic_ids > 0
        r_h = self.relic_proj(self.relic_emb(relic_ids))
        r_pool = _masked_mean_max(r_h, r_mask)

        p_mask = potion_ids > 0
        p_h = self.potion_proj(self.potion_emb(potion_ids))
        p_pool = _masked_mean_max(p_h, p_mask)

        s_h = self.state_enc(torch.cat([state_vec, r_pool, p_pool], dim=-1))
        value = self.value_head(s_h).squeeze(-1)

        a_c = self.card_emb(action_card_ids)
        a_r = self.relic_emb(action_relic_ids)
        a_p = self.potion_emb(action_potion_ids)
        c_h = self.cand_enc(torch.cat([action_feats, a_c, a_r, a_p], dim=-1))

        # Cross-candidate screen context (compares offered cards / map nodes / rest options)
        c_ctx = _masked_mean_max(c_h, action_mask)
        n_act = c_h.shape[1]
        s_exp = s_h.unsqueeze(1).expand(-1, n_act, -1)
        ctx_exp = c_ctx.unsqueeze(1).expand(-1, n_act, -1)

        raw_logits = self.scorer(torch.cat([s_exp, c_h, ctx_exp], dim=-1)).squeeze(-1)
        masked_logits = torch.where(action_mask, raw_logits, torch.full_like(raw_logits, MASK_FILL))
        return masked_logits, value

    def forward_dict(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(*[obs[k] for k in MACRO_OBS_KEYS])

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def verify_macro_model_invariants() -> dict[str, float]:
    """Run 6 mathematical invariant checks (masking, padding, permutation invariance, gradients)."""
    enc = MacroEncoder()
    spec = enc.tensor_spec()
    torch.manual_seed(0)
    model = MacroCandidateActorCritic(spec)

    # Synthetic valid macro obs with 3 relics, 2 potions, 4 valid actions
    obs: dict[str, torch.Tensor] = {
        "state_vec": torch.randn(1, spec["state_dim"]),
        "relic_ids": torch.zeros(1, spec["max_relics"], dtype=torch.long),
        "potion_ids": torch.zeros(1, spec["max_potions"], dtype=torch.long),
        "action_card_ids": torch.zeros(1, spec["max_actions"], dtype=torch.long),
        "action_relic_ids": torch.zeros(1, spec["max_actions"], dtype=torch.long),
        "action_potion_ids": torch.zeros(1, spec["max_actions"], dtype=torch.long),
        "action_feats": torch.randn(1, spec["max_actions"], spec["action_feat_dim"]),
        "action_mask": torch.zeros(1, spec["max_actions"], dtype=torch.bool),
    }
    obs["relic_ids"][0, :3] = torch.tensor([5, 17, 42])
    obs["potion_ids"][0, :2] = torch.tensor([3, 19])
    obs["action_mask"][0, :4] = True
    obs["action_card_ids"][0, :3] = torch.tensor([10, 22, 35])

    logits, val = model.forward_dict(obs)
    probs = torch.softmax(logits, dim=-1)
    max_invalid_prob = float(probs[0, 4:].max().item())
    assert max_invalid_prob == 0.0, f"invalid prob leak: {max_invalid_prob}"

    # 2. Mutating padded action slots changes nothing
    obs_pad = {k: v.clone() for k, v in obs.items()}
    obs_pad["action_feats"][0, 4:] = 999.0
    obs_pad["action_card_ids"][0, 4:] = 77
    logits_p, val_p = model.forward_dict(obs_pad)
    pad_diff = float((logits[0, :4] - logits_p[0, :4]).abs().max().item())
    assert pad_diff == 0.0, f"padded slot leaked: {pad_diff}"

    # 3. Reversing relic & potion order leaves value and logits exact 0 diff (DeepSets invariance)
    obs_perm = {k: v.clone() for k, v in obs.items()}
    obs_perm["relic_ids"][0, :3] = torch.tensor([42, 5, 17])
    obs_perm["potion_ids"][0, :2] = torch.tensor([19, 3])
    logits_perm, val_perm = model.forward_dict(obs_perm)
    perm_val_diff = float((val - val_perm).abs().max().item())
    perm_logit_diff = float((logits[0, :4] - logits_perm[0, :4]).abs().max().item())
    assert perm_val_diff < 1e-6 and perm_logit_diff < 1e-6, f"perm diff: {perm_val_diff}, {perm_logit_diff}"

    # 4. Gradient into masked action features is strictly 0.0
    obs_g = {k: v.clone() for k, v in obs.items()}
    obs_g["action_feats"].requires_grad_(True)
    lg, _ = model.forward_dict(obs_g)
    loss = -torch.log_softmax(lg, dim=-1)[0, 1]
    loss.backward()
    masked_grad = float(obs_g["action_feats"].grad[0, 4:].abs().max().item())
    assert masked_grad == 0.0, f"masked grad leak: {masked_grad}"

    # 5. Policy loss does not flow into value head
    val_head_grad = max(float(p.grad.abs().max().item()) if p.grad is not None else 0.0 for p in model.value_head.parameters())
    assert val_head_grad == 0.0, f"policy->value grad leak: {val_head_grad}"

    return {
        "params": float(model.count_parameters()),
        "max_invalid_prob": max_invalid_prob,
        "pad_diff": pad_diff,
        "perm_val_diff": perm_val_diff,
        "masked_grad": masked_grad,
        "val_head_grad": val_head_grad,
    }


if __name__ == "__main__":
    print("MacroCandidateActorCritic invariants:", verify_macro_model_invariants())
