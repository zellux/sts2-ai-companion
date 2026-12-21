"""One Transformer and two heads for all decisions in a full run."""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from .visible_v4 import PILE_FIELDS
from .identities import InstanceProjection, MONSTERS
from .observation import RunEncoder, TokenBatch


class RunTransformer(nn.Module):
    def __init__(
        self,
        encoder: RunEncoder,
        width: int = 320,
        layers: int = 8,
        heads: int = 8,
        num_value_heads: int = 1,
        value_logits: bool = False,
    ):
        super().__init__()
        if num_value_heads < 1:
            raise ValueError("num_value_heads must be positive")
        self.groups = encoder.groups
        self.inputs = encoder.inputs
        self.num_value_heads = num_value_heads
        self.value_logits = value_logits
        embedding_dim = 64
        self.embeddings = nn.ModuleDict({
            name: nn.Embedding(size, embedding_dim, padding_idx=0)
            for name, size in encoder.vocab_sizes.items()
        })
        self.v4 = encoder.v4
        self.v5 = encoder.v5
        self.projections = nn.ModuleDict({
            name: nn.Linear(feature_dim + sum(v in self.embeddings for v in vocab) * embedding_dim
                            + (PILE_FIELDS * embedding_dim if self.v4 and name == "pile" else 0), width)
            for name, (feature_dim, vocab) in self.groups.items()
        })
        self.token_types = nn.Parameter(torch.empty(len(self.groups), width))
        nn.init.normal_(self.token_types, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width,
                                       dropout=0.0, activation="gelu", batch_first=True,
                                       norm_first=True)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(width)
        self.policy_head = nn.Linear(width, 1)
        self.value_head = nn.Linear(width, num_value_heads)

        self.f6 = encoder.f6
        if self.f6:
            self.monster = nn.Embedding(len(MONSTERS) + 1, width, padding_idx=0)
            nn.init.zeros_(self.monster.weight)
            self.strike = nn.Parameter(torch.zeros(width))
            self.instance = InstanceProjection(width)

    def forward(self, batch: dict[str, TokenBatch]) -> tuple[Categorical, torch.Tensor]:
        tokens = []
        masks = []
        for i, (name, (_, vocab)) in enumerate(self.groups.items()):
            group = batch[name]
            components = [group.features]
            components.extend(self.embeddings[v](ids) for v, ids in zip(vocab, group.ids, strict=True) if v in self.embeddings)
            if self.v4 and name == "pile":
                # Attribute-weighted card embeddings pooled by pile, without
                # adding attention tokens or padding the entire card vocabulary.
                detail = batch["pile_cards"]
                attrs = detail.features[..., 1:]
                mask = detail.features[..., :1] == torch.arange(3, device=attrs.device)
                if self.v5:
                    mask = mask & detail.mask.unsqueeze(-1)
                coeff = (mask.unsqueeze(-1) * attrs.unsqueeze(-2)).flatten(2)
                cards = self.embeddings["card"](detail.ids[0])
                pooled = torch.bmm(coeff.transpose(1, 2), cards)
                norm = mask.sum(1).clamp_min(1).sqrt().unsqueeze(-1)
                pooled = pooled.reshape(len(cards), 3, PILE_FIELDS * cards.shape[-1]) / norm
                components.append(pooled[:, :group.features.shape[1]])
            token = self.projections[name](torch.cat(components, dim=-1)) + self.token_types[i]
            if self.f6 and name == "enemy":
                token = token + self.monster(group.ids[0])
            if self.f6 and name in ("action", "hand"):
                token = token + self.instance(group.ids[-1]) + group.ids[-2].unsqueeze(-1) * self.strike
            tokens.append(token)
            masks.append(group.mask)
        sequence = torch.cat(tokens, dim=1)
        padding = ~torch.cat(masks, dim=1)
        for block in self.blocks:
            sequence = block(sequence, src_key_padding_mask=padding)
        sequence = self.norm(sequence)

        action_mask = batch["action"].mask
        candidates = sequence[:, -action_mask.shape[1]:]
        logits = self.policy_head(candidates).squeeze(-1).float()
        policy = Categorical(logits=logits.masked_fill(~action_mask, -torch.inf))
        values = self.value_head(sequence[:, 0]).float()
        if self.value_logits:
            return policy, values
        if values.shape[1] == 1:
            return policy, values[:, 0].sigmoid()
        return policy, values[:, -1].sigmoid()
