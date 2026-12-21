"""One Transformer and two heads for all decisions in a full run."""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical

from .history import EFFECTS
from .printed_attacks import PrintedAttacks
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
        damage_head: bool = False,
        printed_attacks: bool | str = False,
    ):
        super().__init__()
        if num_value_heads < 1:
            raise ValueError("num_value_heads must be positive")
        self.groups = encoder.groups
        self.num_value_heads = num_value_heads
        self.value_logits = value_logits
        embedding_dim = 64
        self.embeddings = nn.ModuleDict({
            name: nn.Embedding(size, embedding_dim, padding_idx=0)
            for name, size in encoder.vocab_sizes.items()
        })
        self.projections = nn.ModuleDict({
            name: nn.Linear((0 if encoder.f8 and name == "relic" else feature_dim) + (len(vocab) - int("instance" in vocab)) * embedding_dim, width)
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

        if damage_head:
            if not encoder.f6:
                raise ValueError("damage head requires F6")
            # Preserve the control run's sampling RNG after model initialization.
            with torch.random.fork_rng(devices=[]):
                self.effect_head = nn.Linear(width, 4)
        elif encoder.history and not encoder.f6:
            self.effect_head = nn.Linear(width, EFFECTS)

        if printed_attacks and not encoder.f6:
            raise ValueError("printed attacks require masked F6 inputs")
        if printed_attacks == "numeric_v1":
            from .card_text import FIELDS
            self.printed = PrintedAttacks(encoder, width, numeric_width=len(FIELDS))
        else:
            self.printed = PrintedAttacks(encoder, width) if printed_attacks else None

        self.relic_inputs = None
        if encoder.f8:
            from .relic_inputs import RelicInputs
            if printed_attacks != "numeric_v1":
                raise ValueError("F8 requires numeric card inputs")
            self.relic_inputs = RelicInputs(encoder, width)

        self.instance_projection = None
        if encoder.card_instances:
            from .instances import InstanceProjection
            self.instance_projection = InstanceProjection(width)

        self.run_memory = None
        if encoder.remember_run:
            from .run_history import RunMemory
            self.run_memory = RunMemory(width)

    def forward(self, batch: dict[str, TokenBatch], *, chosen: torch.Tensor | None = None):
        tokens = []
        masks = []
        for i, (name, (_, vocab)) in enumerate(self.groups.items()):
            group = batch[name]
            components = [] if self.relic_inputs is not None and name == "relic" else [group.features]
            components.extend(self.embeddings[v](ids) for v, ids in zip(vocab, group.ids, strict=True) if v != "instance")
            token = self.projections[name](torch.cat(components, dim=-1)) + self.token_types[i]
            if self.printed is not None and name in self.printed.columns:
                token = token + self.printed(name, group)
            if self.relic_inputs is not None and name in ("action", "relic"):
                owned = name == "relic"
                token = token + self.relic_inputs(group.ids[0 if owned else 1],
                                                  group.features if owned else None, self.printed.weight)
            if "instance" in vocab:
                token = token + self.instance_projection(group.ids[-1])
            if name == "run" and self.run_memory is not None:
                token = token + self.run_memory(batch["run_history"])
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
        if chosen is not None:
            selected = candidates[torch.arange(len(chosen), device=chosen.device), chosen]
            return policy, values, self.effect_head(selected).float()
        if self.value_logits:
            return policy, values
        if values.shape[1] == 1:
            return policy, values[:, 0].sigmoid()
        return policy, values[:, -1].sigmoid()
