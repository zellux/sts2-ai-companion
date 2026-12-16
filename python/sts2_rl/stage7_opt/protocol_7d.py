"""Stage 7D Protocol: DeckQualityMacroEncoder (Net2Wider extension of 7C Semantic Macro).

Appends 10 explicit deck-quality & campfire-efficiency features to `state_vec` (179 -> 189)
and 6 explicit deck-discipline features to `action_feats` (156 -> 162), fixing the exact
blind spots exposed by the 7C X-ray:
  - 0 / 534 campfires Smithed (HEAL feature previously ignored wasted heal at high HP!)
  - 4 / 100 card removals across 3 Acts
  - 75% card pick rate even in Act 3 (30–33 card bloat!)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..stage2.protocol import Stage2Protocol
from ..stage5.model import MacroCandidateActorCritic
from .protocol_7c import SemanticThreeActMacroEncoder

EXTRA_7D_STATE_DIM = 10
EXTRA_7D_ACTION_DIM = 6


class DeckQualityMacroEncoder(SemanticThreeActMacroEncoder):
    """SemanticThreeActMacroEncoder + explicit deck-quality, upgrade & effective-heal features."""

    def __init__(self, stage2: Stage2Protocol | None = None):
        super().__init__(stage2=stage2)
        self.s7c_state_dim = self.state_dim
        self.s7c_action_feat_dim = self.action_feat_dim
        self.state_dim = self.s7c_state_dim + EXTRA_7D_STATE_DIM
        self.action_feat_dim = self.s7c_action_feat_dim + EXTRA_7D_ACTION_DIM

    def encode(self, run_state: dict[str, Any]) -> dict[str, np.ndarray]:
        base = super().encode(run_state)
        state_vec = base["state_vec"]
        action_feats = base["action_feats"]

        deck = run_state.get("deck", [])
        deck_len = max(1, len(deck))
        hp = float(run_state.get("hp", 80))
        max_hp = max(1.0, float(run_state.get("max_hp", 80)))
        hp_ratio = hp / max_hp
        hp_missing = max(0.0, max_hp - hp)
        act_idx = int(run_state.get("act_index", 0))
        total_floor = float(run_state.get("total_floor", 1))

        upg_cnt = sum(1 for c in deck if int(c.get("upgraded", 0)) > 0)
        upgradable_cnt = sum(1 for c in deck if c.get("upgradable"))
        strike_cnt = sum(1 for c in deck if c.get("kind") == "StrikeIronclad")
        defend_cnt = sum(1 for c in deck if c.get("kind") == "DefendIronclad")
        atk_cnt = sum(1 for c in deck if c.get("card_type") == "Attack")
        skl_cnt = sum(1 for c in deck if c.get("card_type") == "Skill")
        pwr_cnt = sum(1 for c in deck if c.get("card_type") == "Power")

        so = self.s7c_state_dim
        state_vec[so + 0] = float(upg_cnt) / float(deck_len)
        state_vec[so + 1] = float(upgradable_cnt) / float(deck_len)
        state_vec[so + 2] = float(strike_cnt) / float(deck_len)
        state_vec[so + 3] = float(defend_cnt) / float(deck_len)
        state_vec[so + 4] = float(atk_cnt) / float(deck_len)
        state_vec[so + 5] = float(skl_cnt) / float(deck_len)
        state_vec[so + 6] = float(pwr_cnt) / float(deck_len)
        state_vec[so + 7] = min(2.0, max(0.0, float(len(deck) - 18)) / 15.0)
        state_vec[so + 8] = hp_missing / max_hp
        state_vec[so + 9] = min(1.0, total_floor / 51.0)

        actions = run_state.get("actions", [])
        ph = run_state.get("phase", "")
        has_pick_card = any(a.get("type") == "pick_card" for a in actions)

        ao = self.s7c_action_feat_dim
        for idx, act in enumerate(actions[: self.max_actions]):
            atype = act.get("type", "")
            row = action_feats[idx]

            # 0: effective_heal_frac, 1: wasted_heal_frac
            if atype == "rest_option" and act.get("kind") == "HEAL":
                raw_heal = float(act.get("heal_amount", 0.30 * max_hp))
                eff_heal = min(raw_heal, hp_missing)
                wasted = max(0.0, raw_heal - eff_heal)
                row[ao + 0] = eff_heal / max_hp
                row[ao + 1] = wasted / max_hp

            # 2: is_smith_when_healthy
            if atype == "rest_option" and act.get("kind") == "SMITH":
                row[ao + 2] = (1.0 if hp_ratio >= 0.60 else 0.3) if upgradable_cnt > 0 else 0.0

            # 3: is_skip_when_bloated
            if ph == "rewards" and has_pick_card and atype in ("skip_reward", "proceed"):
                row[ao + 3] = min(1.5, max(0.0, float(len(deck) - 14)) / 12.0)

            # 4: is_remove_starter / remove_card
            if atype == "remove_card":
                row[ao + 4] = 1.0 if (strike_cnt + defend_cnt) > 0 else 0.3
            elif atype == "select_card":
                card = act.get("card") or {}
                purpose = str(act.get("purpose", "")).lower()
                ck = card.get("kind", "")
                if "remove" in purpose or "transform" in purpose:
                    row[ao + 4] = 1.0 if ck in ("StrikeIronclad", "DefendIronclad") else 0.0
                elif "upgrade" in purpose:
                    # Signal upgrading high-impact non-starter cards
                    row[ao + 5] = 1.0 if ck not in ("StrikeIronclad", "DefendIronclad") else 0.1

            # 5: is_power_or_upgraded_card (high value density without bloat)
            if atype in ("pick_card", "buy_card"):
                card = act.get("card") or {}
                is_pwr = card.get("card_type") == "Power"
                is_upg = int(card.get("upgraded", 0)) > 0
                if is_pwr or is_upg:
                    row[ao + 5] = 1.0 if is_pwr else 0.7
                elif len(deck) >= 20 and act_idx >= 1:
                    row[ao + 5] = -0.5

        return base


def expand_7c_to_7d_macro_weights(
    old_ckpt_path: Path,
    new_encoder: DeckQualityMacroEncoder,
) -> tuple[MacroCandidateActorCritic, dict[str, int], dict[str, Any]]:
    """Exact zero-loss Net2Wider weight transfer from Stage 7C Macro to Stage 7D Deck-Quality Macro."""
    old_ckpt = torch.load(old_ckpt_path, map_location="cpu", weights_only=False)
    old_sd = old_ckpt["model_state_dict"]
    old_cfg = old_ckpt.get("config", {})
    old_spec = old_ckpt["spec"]

    new_spec = new_encoder.tensor_spec()
    new_model = MacroCandidateActorCritic(
        new_spec,
        state_hidden=int(old_cfg.get("state_hidden", 224)),
        cand_hidden=int(old_cfg.get("cand_hidden", 96)),
    )
    new_sd = new_model.state_dict()

    old_sdim = old_spec["state_dim"]
    new_sdim = new_spec["state_dim"]
    old_adim = old_spec["action_feat_dim"]
    new_adim = new_spec["action_feat_dim"]

    with torch.no_grad():
        for name, old_w in old_sd.items():
            if name not in new_sd:
                continue
            new_w = new_sd[name]
            if old_w.shape == new_w.shape:
                new_w.copy_(old_w)
                continue

            if name == "state_enc.0.weight":
                new_w.zero_()
                new_w[:, :old_sdim].copy_(old_w[:, :old_sdim])
                tail_len = old_w.shape[1] - old_sdim
                assert new_w.shape[1] == new_sdim + tail_len
                new_w[:, new_sdim:].copy_(old_w[:, old_sdim:])
                continue

            if name == "cand_enc.0.weight":
                new_w.zero_()
                new_w[:, :old_adim].copy_(old_w[:, :old_adim])
                tail_len = old_w.shape[1] - old_adim
                assert new_w.shape[1] == new_adim + tail_len
                new_w[:, new_adim:].copy_(old_w[:, old_adim:])
                continue

            raise RuntimeError(f"Unhandled 7D macro expansion mismatch for {name}: {old_w.shape} -> {new_w.shape}")

    new_model.load_state_dict(new_sd)
    return new_model, new_spec, old_cfg
