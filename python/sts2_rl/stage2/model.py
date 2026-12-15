"""Stage 2 SetCandidateActorCritic: Card/Relic/Potion Embeddings + DeepSets/Attention + Cross-Candidate Scorer."""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .baselines import Stage2BasePolicy


def _ortho(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant DeepSets pooling: concat(masked_mean, masked_max).
    x: (B, N, D), mask: (B, N) bool -> (B, 2*D).
    """
    m = mask.to(dtype=x.dtype).unsqueeze(-1)  # (B, N, 1)
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_pool = (x * m).sum(dim=1) / denom

    neg_inf = torch.full_like(x, -1e9)
    max_raw = torch.where(mask.unsqueeze(-1), x, neg_inf).max(dim=1).values
    any_valid = mask.any(dim=1, keepdim=True).to(dtype=x.dtype)
    max_pool = max_raw * any_valid
    return torch.cat([mean_pool, max_pool], dim=-1)


class EnemyAttentionBlock(nn.Module):
    """Lightweight masked multi-head self-attention over variable-length enemy set (ONNX-friendly)."""

    def __init__(self, dim: int = 64, num_heads: int = 2):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = _ortho(nn.Linear(dim, dim * 3))
        self.proj = _ortho(nn.Linear(dim, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            _ortho(nn.Linear(dim, dim)),
            nn.Tanh(),
            _ortho(nn.Linear(dim, dim)),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, E, D), mask: (B, E) bool
        B, E, D = x.shape
        qkv = self.qkv(x).view(B, E, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, E, H, Dh)
        q = q.transpose(1, 2)  # (B, H, E, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, E, E)
        key_mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, E)
        scores = torch.where(key_mask, scores, torch.full_like(scores, -1e9))
        attn = torch.softmax(scores, dim=-1)
        # Zero out attention weights if all keys masked (defensive)
        attn = attn * key_mask.to(dtype=attn.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, E, D)
        out = self.proj(out)

        m = mask.unsqueeze(-1).to(dtype=x.dtype)
        x = self.norm1(x + out) * m
        x = self.norm2(x + self.ffn(x)) * m
        return x


class SetCandidateActorCritic(nn.Module):
    """Stage 2 architecture:
    - Shared discrete Embeddings for Cards (103+), Relics (128+), Potions (50+)
    - DeepSets pooling over Relics, Potions, Hand; Bag-of-Embeddings over Draw/Discard/Exhaust piles
    - Masked Multi-Head Self-Attention + DeepSets pooling over variable-length Enemies
    - Value head reads ONLY fused state embedding
    - Candidate scorer combines (state_emb, cand_emb, valid_candidates_context) and masks invalid slots to -1e9
    """

    def __init__(
        self,
        spec: dict[str, int],
        card_emb_dim: int = 24,
        relic_emb_dim: int = 16,
        potion_emb_dim: int = 16,
        state_hidden: int = 256,
        cand_hidden: int = 96,
    ):
        super().__init__()
        self.spec = dict(spec)
        self.card_emb_dim = card_emb_dim
        self.relic_emb_dim = relic_emb_dim
        self.potion_emb_dim = potion_emb_dim
        self.state_hidden = state_hidden
        self.cand_hidden = cand_hidden

        self.card_emb = nn.Embedding(spec["num_cards"], card_emb_dim, padding_idx=0)
        self.relic_emb = nn.Embedding(spec["num_relics"], relic_emb_dim, padding_idx=0)
        self.potion_emb = nn.Embedding(spec["num_potions"], potion_emb_dim, padding_idx=0)

        self.relic_enc = nn.Sequential(
            _ortho(nn.Linear(relic_emb_dim, 32)),
            nn.Tanh(),
        )
        self.potion_enc = nn.Sequential(
            _ortho(nn.Linear(potion_emb_dim, 24)),
            nn.Tanh(),
        )
        self.hand_enc = nn.Sequential(
            _ortho(nn.Linear(card_emb_dim + spec["hand_feat_dim"], 64)),
            nn.LayerNorm(64),
            nn.Tanh(),
        )
        self.enemy_in = nn.Sequential(
            _ortho(nn.Linear(spec["enemy_dim"], 64)),
            nn.LayerNorm(64),
            nn.Tanh(),
        )
        self.enemy_attn = EnemyAttentionBlock(dim=64, num_heads=2)

        # State fusion dim: global + relics(64) + potions(24) + hand(128) + piles(3*24) + enemies(128)
        fused_dim = spec["global_dim"] + 64 + 24 + 128 + 3 * card_emb_dim + 128
        self.state_mlp = nn.Sequential(
            _ortho(nn.Linear(fused_dim, state_hidden)),
            nn.LayerNorm(state_hidden),
            nn.Tanh(),
            _ortho(nn.Linear(state_hidden, state_hidden)),
            nn.LayerNorm(state_hidden),
            nn.Tanh(),
        )

        # Value head strictly reads only state_emb
        self.value_head = nn.Sequential(
            _ortho(nn.Linear(state_hidden, 128)),
            nn.Tanh(),
            _ortho(nn.Linear(128, 1), gain=1.0),
        )

        # Candidate encoder + cross-candidate context + scorer
        cand_in_dim = spec["action_feat_dim"] + card_emb_dim + potion_emb_dim
        self.cand_enc = nn.Sequential(
            _ortho(nn.Linear(cand_in_dim, cand_hidden)),
            nn.LayerNorm(cand_hidden),
            nn.Tanh(),
        )
        self.scorer = nn.Sequential(
            _ortho(nn.Linear(state_hidden + cand_hidden + 2 * cand_hidden, 128)),
            nn.Tanh(),
            _ortho(nn.Linear(128, 1), gain=0.01),
        )

    def encode_state(
        self,
        global_feats: torch.Tensor,
        enemy_feats: torch.Tensor,
        enemy_mask: torch.Tensor,
        hand_card_ids: torch.Tensor,
        hand_feats: torch.Tensor,
        hand_mask: torch.Tensor,
        pile_counts: torch.Tensor,
        relic_ids: torch.Tensor,
        potion_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Relics set (DeepSets mean + max)
        r_mask = relic_ids > 0
        r_e = self.relic_enc(self.relic_emb(relic_ids))
        relic_ctx = _masked_mean_max(r_e, r_mask)  # (B, 64)

        # Potions set (masked sum)
        p_mask = (potion_ids > 0).to(dtype=global_feats.dtype).unsqueeze(-1)
        p_e = self.potion_enc(self.potion_emb(potion_ids))
        potion_ctx = (p_e * p_mask).sum(dim=1)  # (B, 24)

        # Hand set (DeepSets mean + max)
        h_in = torch.cat([self.card_emb(hand_card_ids), hand_feats], dim=-1)
        h_e = self.hand_enc(h_in)
        hand_ctx = _masked_mean_max(h_e, hand_mask.to(dtype=torch.bool))  # (B, 128)

        # Piles bag-of-embeddings (draw, discard, exhaust)
        pile_emb = torch.matmul(pile_counts, self.card_emb.weight)  # (B, 3, card_emb_dim)
        pile_ctx = pile_emb.reshape(pile_emb.shape[0], -1)  # (B, 72)

        # Enemies set (Masked Self-Attention + DeepSets mean + max)
        e_mask_b = enemy_mask.to(dtype=torch.bool)
        e_h = self.enemy_in(enemy_feats) * e_mask_b.unsqueeze(-1).to(dtype=enemy_feats.dtype)
        e_h = self.enemy_attn(e_h, e_mask_b)
        enemy_ctx = _masked_mean_max(e_h, e_mask_b)  # (B, 128)

        fused = torch.cat(
            [global_feats, relic_ctx, potion_ctx, hand_ctx, pile_ctx, enemy_ctx], dim=-1
        )
        return self.state_mlp(fused)

    def forward(
        self,
        global_feats: torch.Tensor,
        enemy_feats: torch.Tensor,
        enemy_mask: torch.Tensor,
        hand_card_ids: torch.Tensor,
        hand_feats: torch.Tensor,
        hand_mask: torch.Tensor,
        pile_counts: torch.Tensor,
        relic_ids: torch.Tensor,
        potion_ids: torch.Tensor,
        action_card_ids: torch.Tensor,
        action_potion_ids: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_emb = self.encode_state(
            global_feats,
            enemy_feats,
            enemy_mask,
            hand_card_ids,
            hand_feats,
            hand_mask,
            pile_counts,
            relic_ids,
            potion_ids,
        )
        value = self.value_head(state_emb).squeeze(-1)

        a_mask_b = action_mask.to(dtype=torch.bool)
        c_in = torch.cat(
            [action_feats, self.card_emb(action_card_ids), self.potion_emb(action_potion_ids)],
            dim=-1,
        )
        cand_emb = self.cand_enc(c_in)  # (B, A, CH)
        # Cross-candidate context strictly masked over valid actions
        cand_ctx = _masked_mean_max(cand_emb, a_mask_b)  # (B, 2*CH)

        num_actions = action_feats.shape[1]
        state_exp = state_emb.unsqueeze(1).expand(-1, num_actions, -1)
        ctx_exp = cand_ctx.unsqueeze(1).expand(-1, num_actions, -1)
        raw_logits = self.scorer(torch.cat([state_exp, cand_emb, ctx_exp], dim=-1)).squeeze(-1)

        masked_logits = torch.where(
            a_mask_b, raw_logits, torch.full_like(raw_logits, -1e9)
        )
        return masked_logits, value

    def forward_dict(self, obs_t: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(
            obs_t["global_feats"],
            obs_t["enemy_feats"],
            obs_t["enemy_mask"],
            obs_t["hand_card_ids"],
            obs_t["hand_feats"],
            obs_t["hand_mask"],
            obs_t["pile_counts"],
            obs_t["relic_ids"],
            obs_t["potion_ids"],
            obs_t["action_card_ids"],
            obs_t["action_potion_ids"],
            obs_t["action_feats"],
            obs_t["action_mask"],
        )

    def get_value_dict(self, obs_t: dict[str, torch.Tensor]) -> torch.Tensor:
        state_emb = self.encode_state(
            obs_t["global_feats"],
            obs_t["enemy_feats"],
            obs_t["enemy_mask"],
            obs_t["hand_card_ids"],
            obs_t["hand_feats"],
            obs_t["hand_mask"],
            obs_t["pile_counts"],
            obs_t["relic_ids"],
            obs_t["potion_ids"],
        )
        return self.value_head(state_emb).squeeze(-1)

    def get_action_and_value(
        self,
        obs_t: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward_dict(obs_t)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


class Stage2TorchPolicyAdapter(Stage2BasePolicy):
    def __init__(
        self,
        model: SetCandidateActorCritic,
        name: str = "stage2_ppo",
        deterministic: bool = True,
    ):
        self.model = model
        self.model.eval()
        self.name = name
        self.deterministic = deterministic

    @torch.no_grad()
    def act(
        self,
        raw_state: dict[str, Any],
        obs: dict[str, np.ndarray],
        rng: random.Random,
    ) -> int:
        obs_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
        logits, _ = self.model.forward_dict(obs_t)
        if self.deterministic:
            return int(torch.argmax(logits[0]).item())
        probs = F.softmax(logits[0], dim=-1).numpy()
        valid = np.flatnonzero(obs["action_mask"])
        r = rng.random()
        cdf = 0.0
        for idx in valid:
            cdf += float(probs[idx])
            if r <= cdf:
                return int(idx)
        return int(valid[-1])


class Stage2OnnxWrapper(nn.Module):
    def __init__(self, model: SetCandidateActorCritic):
        super().__init__()
        self.model = model

    def forward(
        self,
        global_feats: torch.Tensor,
        enemy_feats: torch.Tensor,
        enemy_mask: torch.Tensor,
        hand_card_ids: torch.Tensor,
        hand_feats: torch.Tensor,
        hand_mask: torch.Tensor,
        pile_counts: torch.Tensor,
        relic_ids: torch.Tensor,
        potion_ids: torch.Tensor,
        action_card_ids: torch.Tensor,
        action_potion_ids: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.model(
            global_feats,
            enemy_feats,
            enemy_mask,
            hand_card_ids,
            hand_feats,
            hand_mask,
            pile_counts,
            relic_ids,
            potion_ids,
            action_card_ids,
            action_potion_ids,
            action_feats,
            action_mask,
        )
        probs = torch.softmax(logits, dim=-1)
        return logits, probs, value
