"""Candidate-scoring Actor-Critic MLP (state vector + per-candidate features -> masked logits, state -> V)."""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .baselines import BasePolicy


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class CandidateActorCritic(nn.Module):
    """M2 architecture:
    - State encoder: state_vec -> state_emb
    - Value head: reads ONLY state_emb -> V(s)
    - Policy head: scores each candidate i from (state_emb, action_feats[i]) -> logit_i
    - Masking: padded / invalid candidates set to -1e9 before softmax.
    """

    def __init__(
        self,
        state_dim: int,
        action_feat_dim: int,
        hidden_dim: int = 128,
        action_hidden_dim: int = 64,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_feat_dim = int(action_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_hidden_dim = int(action_hidden_dim)

        self.state_encoder = nn.Sequential(
            _ortho_init(nn.Linear(state_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

        # Value head strictly reads only the encoded state representation.
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, 64)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 1), gain=1.0),
        )

        self.action_encoder = nn.Sequential(
            _ortho_init(nn.Linear(action_feat_dim, action_hidden_dim)),
            nn.LayerNorm(action_hidden_dim),
            nn.Tanh(),
        )

        self.scorer = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim + action_hidden_dim, 64)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 1), gain=0.01),
        )

    def forward(
        self,
        state_vec: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute masked action logits (B, A) and state value (B,)."""
        state_emb = self.state_encoder(state_vec)  # (B, H)
        value = self.value_head(state_emb).squeeze(-1)  # (B,)

        act_emb = self.action_encoder(action_feats)  # (B, A, AH)
        num_actions = action_feats.shape[1]
        state_exp = state_emb.unsqueeze(1).expand(-1, num_actions, -1)  # (B, A, H)
        pair = torch.cat([state_exp, act_emb], dim=-1)  # (B, A, H + AH)
        raw_logits = self.scorer(pair).squeeze(-1)  # (B, A)

        # Mask padded/invalid slots strictly before softmax.
        mask_bool = action_mask.to(dtype=torch.bool)
        masked_logits = torch.where(
            mask_bool, raw_logits, torch.full_like(raw_logits, -1e9)
        )
        return masked_logits, value

    def get_value(self, state_vec: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.state_encoder(state_vec)).squeeze(-1)

    def get_action_and_value(
        self,
        state_vec: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(state_vec, action_feats, action_mask)
        dist = Categorical(logits=logits)
        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


class TorchPolicyAdapter(BasePolicy):
    """Wraps CandidateActorCritic for the evaluation harness."""

    def __init__(
        self,
        model: CandidateActorCritic,
        name: str = "torch_policy",
        deterministic: bool = True,
        device: str | torch.device = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.name = name
        self.deterministic = deterministic
        self.device = torch.device(device)

    @torch.no_grad()
    def act(
        self,
        raw_state: dict[str, Any],
        state_vec: np.ndarray,
        action_feats: np.ndarray,
        action_mask: np.ndarray,
        rng: random.Random,
    ) -> int:
        s_t = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
        af_t = torch.from_numpy(action_feats).unsqueeze(0).to(self.device)
        m_t = torch.from_numpy(action_mask.astype(bool)).unsqueeze(0).to(self.device)
        logits, _ = self.model(s_t, af_t, m_t)
        if self.deterministic:
            return int(torch.argmax(logits[0]).item())
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        # Sample using episode rng for 100% deterministic evaluation replay.
        r = rng.random()
        cdf = 0.0
        valid = np.flatnonzero(action_mask)
        for idx in valid:
            cdf += float(probs[idx])
            if r <= cdf:
                return int(idx)
        return int(valid[-1])

    @torch.no_grad()
    def top_k(
        self,
        state_vec: np.ndarray,
        action_feats: np.ndarray,
        action_mask: np.ndarray,
        k: int = 3,
    ) -> tuple[list[tuple[int, float]], float]:
        """Return top-k (action_index, policy_preference_prob) and state value estimate."""
        s_t = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
        af_t = torch.from_numpy(action_feats).unsqueeze(0).to(self.device)
        m_t = torch.from_numpy(action_mask.astype(bool)).unsqueeze(0).to(self.device)
        logits, value = self.model(s_t, af_t, m_t)
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        valid = np.flatnonzero(action_mask)
        ranked = sorted(((int(i), float(probs[i])) for i in valid), key=lambda x: x[1], reverse=True)
        return ranked[:k], float(value[0].item())


class OnnxExportWrapper(nn.Module):
    """ONNX export wrapper returning (masked_logits, probs, value)."""

    def __init__(self, model: CandidateActorCritic):
        super().__init__()
        self.model = model

    def forward(
        self,
        state_vec: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.model(state_vec, action_feats, action_mask)
        probs = torch.softmax(logits, dim=-1)
        return logits, probs, value
