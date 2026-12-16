"""Cycle 5 (Stage 7E) Zero-Blindspot Protocol & Net2Wider Transfer.

Fixes the two highest-ROI smoking guns exposed by `diagnose.py` on Stage 7D:
  1. Full STS2 Relic Vocabulary (~305 relics, eliminating 106/106 unknown Ancient/Boss relics!)
     + remaining 22 powers + 41 cards -> `contracts/stage7e_protocol.json`.
  2. `Cycle5MacroEncoder`: explicitly exposes `+1 Max Energy` relics, bonus turn-energy relics,
     and cleanly separates `StrikeIronclad` removal vs `DefendIronclad` protection + non-starter Smithing
     (fixing 7D's `199 Defend / 0 Strike` removal bug and `58 Defend` top-Smithed bug!).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from ..protocol import CONTRACTS_DIR, ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.model import SetCandidateActorCritic
from ..stage2.protocol import Stage2Protocol, load_stage2_protocol
from ..stage5.model import MacroCandidateActorCritic
from .protocol_7c import load_or_build_7c_combat_protocol
from .protocol_7d import DeckQualityMacroEncoder

STAGE7E_PROTOCOL_PATH = CONTRACTS_DIR / "stage7e_protocol.json"

# All 12 permanent +1 Max Energy relics verified directly from sts2-core/src/content/relics/
MAX_ENERGY_RELICS: frozenset[str] = frozenset({
    "Bread",
    "PhilosophersStone",
    "PaelsFlesh",
    "Sozu",
    "WhisperingEarring",
    "SpikedGauntlets",
    "VelvetChoker",
    "Ectoplasm",
    "BloodSoakedRose",
    "BlessedAntler",
    "PumpkinCandle",
    "PrismaticGem",
})

# High-value turn-energy & draw/scaling Ancient/Boss relics
BONUS_ENERGY_OR_SCALING_RELICS: frozenset[str] = frozenset({
    "Lantern",
    "HappyFlower",
    "Nunchaku",
    "ArtOfWar",
    "GremlinHorn",
    "VenerableTeaSet",
    "BoomingConch",
    "VeryHotCocoa",
    "PaelsTears",
    "SealOfGold",
    "Chandelier",
    "Candelabra",
    "IvoryTile",
    "RunicPyramid",
    "SneckoEye",
    "BlackStar",
    "PandorasBox",
    "Astrolabe",
})

EXTRA_7E_POWERS: list[str] = [
    "Confused",
    "FlexPotion",
    "Mangle",
    "Burrowed",
    "Flutter",
    "Curious",
    "Focus",
    "FocusedStrike",
    "DrawCardsNextTurn",
    "EnergyNextTurn",
    "FreePower",
    "Mayhem",
    "WasteAway",
    "BattlewornDummyTimeLimit",
    "NoBlock",
    "Colossus",
    "Duplication",
    "Entropy",
    "Soar",
    "Hang",
    "NoDraw",
    "Blur",
    "Equilibrium",
    "Retain",
]

EXTRA_7E_CARDS: list[str] = [
    "Relax",
    "Metamorphosis",
    "Exterminate",
    "NeowsFury",
    "PoorSleep",
    "HighFive",
    "WroughtInWar",
    "ShiningStrike",
    "DaggerSpray",
    "Debris",
    "DrainPower",
    "FocusedStrike",
    "Graveblast",
    "CollisionCourse",
    "PhotonCut",
    "MadScience",
    "Ftl",
    "ColdSnap",
    "ThrummingHatchet",
    "Fetch",
    "Bite",
    "Apparition",
    "JAX",
    "RitualDagger",
    "Discovery",
    "Chrysalis",
    "Transmutation",
    "Apotheosis",
    "HandOfGreed",
    "SadisticNature",
    "Magnetism",
    "Mayhem",
    "DarkShackles",
    "PanicButton",
    "GoodInstincts",
    "SwiftStrike",
    "FlashOfSteel",
    "Trip",
    "Blind",
    "DeepBreath",
    "Purity",
]


def _scan_all_spireborn_relics() -> list[str]:
    """Scan all `pub struct <RelicName>;` declarations from spireborn's content/relics/*.rs."""
    relic_dir = ROOT / "third_party" / "spireborn" / "crates" / "sts2-core" / "src" / "content" / "relics"
    found: set[str] = set()
    if relic_dir.exists():
        for p in sorted(relic_dir.glob("*.rs")):
            if p.name in ("mod.rs", "display.rs", "text.rs", "egg_relic_helper.rs"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r"pub\s+struct\s+([A-Z][A-Za-z0-9]+)\s*[;{]", txt):
                found.add(m.group(1))
    # Fallback union with known energy & ancient relics in case spireborn path is absent
    found.update(MAX_ENERGY_RELICS)
    found.update(BONUS_ENERGY_OR_SCALING_RELICS)
    return sorted(found)


def load_or_build_7e_protocol(path: Path = STAGE7E_PROTOCOL_PATH) -> Stage2Protocol:
    """Append ALL STS2 relics + remaining powers/cards onto 7C protocol, preserving all prior indices 1:1."""
    if not path.exists():
        # Ensure 7C protocol exists first
        load_or_build_7c_combat_protocol()
        base_raw = json.loads((CONTRACTS_DIR / "stage7c_combat_protocol.json").read_text(encoding="utf-8"))
        vocab = base_raw["vocab"]

        cur_relics = list(vocab["relics"])
        for r in _scan_all_spireborn_relics():
            if r not in cur_relics:
                cur_relics.append(r)
        vocab["relics"] = cur_relics

        cur_powers = list(vocab["powers"])
        for pw in EXTRA_7E_POWERS:
            if pw not in cur_powers:
                cur_powers.append(pw)
        vocab["powers"] = cur_powers

        cur_cards = list(vocab["cards"])
        for c in EXTRA_7E_CARDS:
            if c not in cur_cards:
                cur_cards.append(c)
        vocab["cards"] = cur_cards

        base_raw["stage"] = "stage7e-zero-blindspot-v3"
        base_raw["act"] = "ALL_3_ACTS"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(base_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    return load_stage2_protocol(path)


def expand_7d_to_7e_combat_weights(
    old_ckpt_path: Path,
    new_protocol: Stage2Protocol,
) -> tuple[SetCandidateActorCritic, dict[str, int], dict[str, Any]]:
    """Exact zero-loss Net2Wider weight transfer from 7D Combat v3 to 7E Zero-Blindspot Combat v4."""
    old_ckpt = torch.load(old_ckpt_path, map_location="cpu", weights_only=False)
    old_sd = old_ckpt["model_state_dict"]
    old_cfg = old_ckpt.get("config", {})
    old_spec = old_ckpt["spec"]

    new_enc = Stage2Encoder(new_protocol)
    new_spec = new_enc.tensor_spec()
    new_model = SetCandidateActorCritic(
        new_spec,
        card_emb_dim=24,
        relic_emb_dim=16,
        potion_emb_dim=16,
        state_hidden=int(old_cfg.get("state_hidden", 256)),
        cand_hidden=int(old_cfg.get("cand_hidden", 96)),
    )
    new_sd = new_model.state_dict()

    old_num_powers = old_spec["enemy_dim"] - 8 - len(new_protocol.intent_to_idx)
    new_num_powers = len(new_protocol.power_to_idx)
    old_num_cards = old_spec["num_cards"]
    new_num_cards = new_spec["num_cards"]
    old_num_relics = old_spec["num_relics"]
    new_num_relics = new_spec["num_relics"]

    with torch.no_grad():
        for name, old_w in old_sd.items():
            if name not in new_sd:
                continue
            new_w = new_sd[name]
            if old_w.shape == new_w.shape:
                new_w.copy_(old_w)
                continue

            if name == "card_emb.weight":
                new_w[:old_num_cards].copy_(old_w)
                new_w[old_num_cards:].copy_(old_w[1:2].expand(new_num_cards - old_num_cards, -1))
                continue

            if name == "relic_emb.weight":
                new_w[:old_num_relics].copy_(old_w)
                new_w[old_num_relics:].copy_(old_w[1:2].expand(new_num_relics - old_num_relics, -1))
                continue

            if name == "state_mlp.0.weight":
                new_w.zero_()
                new_w[:, :18].copy_(old_w[:, :18])
                new_w[:, 18 : 18 + old_num_powers].copy_(old_w[:, 18 : 18 + old_num_powers])
                tail_old_off = 18 + old_num_powers
                tail_new_off = 18 + new_num_powers
                assert new_w.shape[1] - tail_new_off == old_w.shape[1] - tail_old_off
                new_w[:, tail_new_off:].copy_(old_w[:, tail_old_off:])
                continue

            if name == "enemy_in.0.weight":
                new_w.zero_()
                new_w[:, : old_w.shape[1]].copy_(old_w)
                continue

            raise RuntimeError(f"Unhandled 7E combat expansion mismatch for {name}: {old_w.shape} -> {new_w.shape}")

    new_model.load_state_dict(new_sd)
    return new_model, new_spec, old_cfg


EXTRA_7E_ACTION_DIM = 6


class Cycle5MacroEncoder(DeckQualityMacroEncoder):
    """DeckQualityMacroEncoder upgraded with full 305-relic / 178-card vocab + Energy-Relic & Strike-vs-Defend semantics."""

    def __init__(self, stage2: Stage2Protocol | None = None):
        proto = stage2 or load_or_build_7e_protocol()
        super().__init__(stage2=proto)
        self.s7d_action_feat_dim = self.action_feat_dim
        self.action_feat_dim = self.s7d_action_feat_dim + EXTRA_7E_ACTION_DIM

    def encode(self, run_state: dict[str, Any]) -> dict[str, np.ndarray]:
        base = super().encode(run_state)
        action_feats = base["action_feats"]

        deck = run_state.get("deck", [])
        deck_len = max(1, len(deck))
        strike_cnt = sum(1 for c in deck if c.get("kind") == "StrikeIronclad")
        defend_cnt = sum(1 for c in deck if c.get("kind") == "DefendIronclad")
        skill_frac = sum(1 for c in deck if c.get("card_type") == "Skill") / float(deck_len)
        non_starter_upgradable = any(
            c.get("upgradable") and c.get("kind") not in ("StrikeIronclad", "DefendIronclad") for c in deck
        )

        actions = run_state.get("actions", [])
        ao = self.s7d_action_feat_dim
        for idx, act in enumerate(actions[: self.max_actions]):
            atype = act.get("type", "")
            row = action_feats[idx]

            # 0: permanent +1 Max Energy relic; 1: bonus turn-energy / scaling relic
            rk = ""
            if atype in ("ancient_option", "take_relic"):
                rk = str(act.get("relic_kind") or act.get("kind") or "")
            elif atype == "buy_relic" or (atype == "claim_reward" and act.get("reward_kind") in ("relic", "wax_relic")):
                rk = str(act.get("kind") or "")
            if rk:
                if rk in MAX_ENERGY_RELICS:
                    row[ao + 0] = 1.0
                if rk in BONUS_ENERGY_OR_SCALING_RELICS:
                    row[ao + 1] = 1.0

            # 2: strictly remove Strike/Curse (NOT Defend!)
            # 3: warning flag for removing Defend while Strikes remain or defends <= 4
            # 4: strictly upgrade high-value non-starter card (NOT Defend/Strike!)
            if atype == "select_card":
                card = act.get("card") or {}
                purpose = str(act.get("purpose", "")).lower()
                ck = card.get("kind", "")
                ctype = card.get("card_type", "")
                if "remove" in purpose or "transform" in purpose:
                    if ck == "StrikeIronclad" or ctype == "Curse":
                        row[ao + 2] = 1.0
                    elif ck == "DefendIronclad" and (strike_cnt > 0 or defend_cnt <= 4):
                        row[ao + 3] = 1.0
                elif "upgrade" in purpose or "smith" in purpose:
                    if ck not in ("StrikeIronclad", "DefendIronclad"):
                        row[ao + 4] = 1.0 if (ctype == "Power" or ck == "Bash") else 0.75
                    elif non_starter_upgradable:
                        row[ao + 4] = -0.5

            # 5: block-skill value signal when deck is attack-heavy / low on block skills
            if atype in ("pick_card", "buy_card"):
                card = act.get("card") or {}
                if card.get("card_type") == "Skill" and card.get("gains_block") and skill_frac < 0.35:
                    row[ao + 5] = 1.0

        return base


def expand_7d_to_7e_macro_weights(
    old_ckpt_path: Path,
    new_encoder: Cycle5MacroEncoder,
) -> tuple[MacroCandidateActorCritic, dict[str, int], dict[str, Any]]:
    """Exact zero-loss Net2Wider transfer from 7D Macro (128 relics, 103 cards) to Cycle 5 (305 relics, 178 cards)."""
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

    old_num_cards = old_spec["num_cards"]
    new_num_cards = new_spec["num_cards"]
    old_num_relics = old_spec["num_relics"]
    new_num_relics = new_spec["num_relics"]
    old_sdim = old_spec["state_dim"]
    new_sdim = new_spec["state_dim"]
    old_adim = old_spec["action_feat_dim"]
    new_adim = new_spec["action_feat_dim"]

    # In ThreeActMacroEncoder, state_vec layout is:
    # [prefix(18 + 3 + len(MACRO_PHASES) + len(ALL_BOSS_IDS)) | deck_multiset(num_cards) | 7C_ev(32) | 7D_deckq(10)]
    extra_tail_after_cards = 32 + 10
    card_off = old_sdim - extra_tail_after_cards - old_num_cards
    assert new_sdim == card_off + new_num_cards + extra_tail_after_cards, (
        f"Unexpected state_vec layout: old_sdim={old_sdim}, new_sdim={new_sdim}, card_off={card_off}"
    )

    with torch.no_grad():
        for name, old_w in old_sd.items():
            if name not in new_sd:
                continue
            new_w = new_sd[name]
            if old_w.shape == new_w.shape:
                new_w.copy_(old_w)
                continue

            if name == "card_emb.weight":
                new_w[:old_num_cards].copy_(old_w)
                new_w[old_num_cards:].copy_(old_w[1:2].expand(new_num_cards - old_num_cards, -1))
                continue

            if name == "relic_emb.weight":
                new_w[:old_num_relics].copy_(old_w)
                new_w[old_num_relics:].copy_(old_w[1:2].expand(new_num_relics - old_num_relics, -1))
                continue

            # state_enc.0.weight: [prefix | deck_multiset(num_cards) | 7C_ev(32)+7D_deckq(10) | r_pool(64)+p_pool(48)]
            if name == "state_enc.0.weight":
                new_w.zero_()
                # 1. prefix before deck multiset
                new_w[:, :card_off].copy_(old_w[:, :card_off])
                # 2. old deck multiset cols
                new_w[:, card_off : card_off + old_num_cards].copy_(old_w[:, card_off : card_off + old_num_cards])
                # 3. new card multiset cols copy __UNKNOWN__ card col (card_off + 1) for exact step-0 parity!
                unk_col = old_w[:, card_off + 1 : card_off + 2]
                new_w[:, card_off + old_num_cards : card_off + new_num_cards].copy_(
                    unk_col.expand(-1, new_num_cards - old_num_cards)
                )
                # 4. tail (7C_ev + 7D_deckq + r_pool + p_pool)
                old_tail_off = card_off + old_num_cards
                new_tail_off = card_off + new_num_cards
                assert new_w.shape[1] - new_tail_off == old_w.shape[1] - old_tail_off
                new_w[:, new_tail_off:].copy_(old_w[:, old_tail_off:])
                continue

            # cand_enc.0.weight: [action_feats(adim) | card_emb(24) | relic_emb(24) | potion_emb(16)]
            if name == "cand_enc.0.weight":
                new_w.zero_()
                new_w[:, :old_adim].copy_(old_w[:, :old_adim])
                tail_len = old_w.shape[1] - old_adim
                assert new_w.shape[1] == new_adim + tail_len
                new_w[:, new_adim:].copy_(old_w[:, old_adim:])
                continue

            raise RuntimeError(f"Unhandled 7E macro expansion mismatch for {name}: {old_w.shape} -> {new_w.shape}")

    new_model.load_state_dict(new_sd)
    return new_model, new_spec, old_cfg
