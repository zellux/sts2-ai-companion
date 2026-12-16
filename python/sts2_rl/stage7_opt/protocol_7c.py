"""Stage 7C Protocols: Combat v2 (Act 2/3 Boss & Late-Game Power Vocab) & Semantic Event Macro Encoder."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..protocol import CONTRACTS_DIR, ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.model import SetCandidateActorCritic
from ..stage2.protocol import Stage2Protocol, load_stage2_protocol
from ..stage6.protocol import ALL_BOSS_IDS, MAX_3ACT_ACTIONS, MAX_3ACT_POTIONS, MAX_3ACT_RELICS, ThreeActMacroEncoder

STAGE7C_COMBAT_PROTOCOL_PATH = CONTRACTS_DIR / "stage7c_combat_protocol.json"

# All newly discovered Act 2/3 Boss, Elite, and Ironclad late-game powers (appended after Stage 2 vocab!)
EXTRA_7C_POWERS: list[str] = [
    "Sandpit",
    "CrabRage",
    "BackAttackLeft",
    "BackAttackRight",
    "Surrounded",
    "Reattach",
    "WitheringPresence",
    "Adaptable",
    "Nemesis",
    "Plating",
    "Inferno",
    "CrimsonMantle",
    "Cruelty",
    "HardToKill",
    "VitalSpark",
    "PaperCuts",
    "PersonalHive",
    "Slow",
    "Hex",
    "Demise",
    "Imbalanced",
    "Territorial",
    "Stampede",
    "Tainted",
    "ChainsOfBinding",
    "Infested",
    "Plow",
    "Vicious",
    "Dampen",
    "Clarity",
    "Stock",
    "Disintegration",
    "Radiance",
    "Pyre",
    "MindRot",
    "SetupStrike",
    "RetainHand",
    "Galvanic",
    "ReptileTrinket",
    "Hatch",
    "PossessStrength",
    "PossessSpeed",
    "Hellraiser",
    "Aggression",
    "Rampart",
    "Unmovable",
    "Tender",
    "HighVoltage",
    "ShacklingPotion",
    "EscapeArtist",
    "SelfFormingClay",
    "Sloth",
    "FreeAttack",
    "PainfulStabs",
    "Swipe",
    "SpeedPotion",
    "Panache",
    "Buffer",
    "BlockNextTurn",
    "Slumber",
    "Juggling",
    "Enrage",
    "Asleep",
    "Ringing",
]

# Boss/Event status cards, tokens, and colorless cards encountered in Act 2/3 combats
EXTRA_7C_CARDS: list[str] = [
    "FranticEscape",
    "GiantRock",
    "Wither",
    "Toxic",
    "Infection",
    "Bolas",
    "Equilibrium",
    "UltimateStrike",
    "UltimateDefend",
    "ThinkingAhead",
    "Calamity",
    "Splash",
    "Panache",
    "Volley",
    "Rend",
    "Murder",
    "Finesse",
    "Prolong",
    "DramaticEntrance",
    "BeatDown",
    "Restlessness",
    "Salvo",
    "MindBlast",
    "SecretTechnique",
    "SecretWeapon",
    "Scrawl",
    "TheGambit",
    "PrepTime",
    "Impatience",
    "Nostalgia",
    "MasterOfStrategy",
    "Catastrophe",
    "GoldAxe",
    "Disintegration",
]


def load_or_build_7c_combat_protocol(path: Path = STAGE7C_COMBAT_PROTOCOL_PATH) -> Stage2Protocol:
    """Append Act 2/3 powers and cards to Stage 2 protocol while preserving all existing indices 1:1."""
    if not path.exists():
        base_raw = json.loads((CONTRACTS_DIR / "stage2_protocol.json").read_text(encoding="utf-8"))
        vocab = base_raw["vocab"]

        cur_powers = list(vocab["powers"])
        for p in EXTRA_7C_POWERS:
            if p not in cur_powers:
                cur_powers.append(p)
        vocab["powers"] = cur_powers

        cur_cards = list(vocab["cards"])
        for c in EXTRA_7C_CARDS:
            if c not in cur_cards:
                cur_cards.append(c)
        vocab["cards"] = cur_cards

        base_raw["stage"] = "stage7c-multiact-vocab-v2"
        base_raw["act"] = "ALL_3_ACTS"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(base_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    return load_stage2_protocol(path)


def expand_combat_model_weights(
    old_ckpt_path: Path,
    new_protocol: Stage2Protocol,
) -> tuple[SetCandidateActorCritic, dict[str, int], dict[str, Any]]:
    """Zero-loss Net2Wider weight transfer from Stage 7A/Stage 2 checkpoint to Stage 7C Combat v2."""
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

    with torch.no_grad():
        for name, old_w in old_sd.items():
            if name not in new_sd:
                continue
            new_w = new_sd[name]
            if old_w.shape == new_w.shape:
                new_w.copy_(old_w)
                continue

            # Expand embedding rows (card_emb) — copy __UNKNOWN__ row (idx 1) so even new cards preserve step-0 logits!
            if name == "card_emb.weight":
                new_w[:old_num_cards].copy_(old_w)
                new_w[old_num_cards:].copy_(old_w[1:2].expand(new_num_cards - old_num_cards, -1))
                continue

            # Expand state_mlp.0.weight: [18 scalars | powers | 4+prompts | 416 fused ctx]
            if name == "state_mlp.0.weight":
                new_w.zero_()
                new_w[:, :18].copy_(old_w[:, :18])
                new_w[:, 18 : 18 + old_num_powers].copy_(old_w[:, 18 : 18 + old_num_powers])
                tail_old_off = 18 + old_num_powers
                tail_new_off = 18 + new_num_powers
                tail_len = old_w.shape[1] - tail_old_off
                assert new_w.shape[1] == tail_new_off + tail_len, (
                    f"state_mlp.0 tail mismatch: {new_w.shape[1]} vs {tail_new_off + tail_len}"
                )
                new_w[:, tail_new_off:].copy_(old_w[:, tail_old_off:])
                continue

            # Expand enemy_in.0.weight: [8+intents | powers]
            if name == "enemy_in.0.weight":
                new_w.zero_()
                new_w[:, : old_w.shape[1]].copy_(old_w)
                continue

            raise RuntimeError(f"Unhandled weight expansion shape mismatch for {name}: {old_w.shape} -> {new_w.shape}")

    new_model.load_state_dict(new_sd)
    return new_model, new_spec, old_cfg


# ==================== STAGE 7C SEMANTIC EVENT MACRO ENCODER ====================

EVENT_HASH_DIM = 32
OPTION_HASH_DIM = 32
EVENT_SEMANTIC_FLAGS = 12


def _signed_hash_add(vec: np.ndarray, offset: int, dim: int, key: str, weight: float = 1.0) -> None:
    if not key:
        return
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    v1 = int.from_bytes(h[:4], "little")
    v2 = int.from_bytes(h[4:], "little")
    idx1 = v1 % dim
    sgn1 = 1.0 if (v1 >> 31) == 0 else -1.0
    idx2 = v2 % dim
    sgn2 = 1.0 if (v2 >> 31) == 0 else -1.0
    vec[offset + idx1] += weight * sgn1
    if idx2 != idx1:
        vec[offset + idx2] += 0.5 * weight * sgn2


def _event_semantic_flags(tag: str, text_key: str) -> np.ndarray:
    """Extract 12 human-interpretable semantic flags from visible event tag/text_key."""
    s = f"{tag} {text_key}".upper()
    flags = np.zeros(EVENT_SEMANTIC_FLAGS, dtype=np.float32)
    flags[0] = 1.0 if any(k in s for k in ("LEAVE", "SKIP", "GIVE_UP", "IGNORE", "PROCEED", "BACK", "NO", "REFUSE")) else 0.0
    flags[1] = 1.0 if any(k in s for k in ("HEAL", "REST", "BATHE", "EAT", "DRINK", "SLEEP", "NAP", "RECOVERY")) else 0.0
    flags[2] = 1.0 if any(k in s for k in ("BUY", "GOLD", "COIN", "PURCHASE", "PAY", "SHOP")) else 0.0
    flags[3] = 1.0 if any(k in s for k in ("UPGRADE", "SMITH", "FORGE", "SHARPEN", "TRAIN")) else 0.0
    flags[4] = 1.0 if any(k in s for k in ("REMOVE", "PURGE", "TRANSFORM", "FORGET", "BURN", "DESTROY")) else 0.0
    flags[5] = 1.0 if any(k in s for k in ("RELIC", "TAKE", "CLAIM", "GRAB", "NAB", "TREASURE", "CHEST", "EGG")) else 0.0
    flags[6] = 1.0 if any(k in s for k in ("CARD", "READ", "BOOK", "PASSAGE", "STUDY", "DECIPHER", "LEARN")) else 0.0
    flags[7] = 1.0 if any(k in s for k in ("POTION", "BOTTLE", "BREW", "TONIC")) else 0.0
    flags[8] = 1.0 if any(k in s for k in ("FIGHT", "SMASH", "ATTACK", "KILL", "BATTLE", "AMBUSH", "HUNT")) else 0.0
    flags[9] = 1.0 if any(k in s for k in ("CURSE", "BLOOD", "PAIN", "SACRIFICE", "BLEED", "FEED")) else 0.0
    flags[10] = 1.0 if "BIG" in s else 0.0
    flags[11] = 1.0 if "SMALL" in s else 0.0
    return flags


class SemanticThreeActMacroEncoder(ThreeActMacroEncoder):
    """ThreeActMacroEncoder upgraded with full `?` Event & Option semantic encoding."""

    def __init__(self, stage2: Stage2Protocol | None = None):
        super().__init__(stage2=stage2)
        self.base_state_dim = self.state_dim
        self.base_action_feat_dim = self.action_feat_dim
        # Append event_id hash (32d) to state_vec
        self.state_dim = self.base_state_dim + EVENT_HASH_DIM
        # Append event_id hash (32d) + (event_id, tag/text_key) hash (32d) + 12 semantic flags to action_feats
        self.action_feat_dim = self.base_action_feat_dim + EVENT_HASH_DIM + OPTION_HASH_DIM + EVENT_SEMANTIC_FLAGS

    def encode(self, run_state: dict[str, Any]) -> dict[str, np.ndarray]:
        base = super().encode(run_state)
        state_vec = base["state_vec"]
        action_feats = base["action_feats"]

        actions = run_state.get("actions", [])
        # Inject current event_id hash into state_vec when inside an event room
        ev_id_state = ""
        for act in actions:
            if act.get("type") == "event_option" and act.get("event_id"):
                ev_id_state = str(act["event_id"])
                break
        if ev_id_state:
            _signed_hash_add(state_vec, self.base_state_dim, EVENT_HASH_DIM, f"EV:{ev_id_state}", 1.0)

        for idx, act in enumerate(actions[: self.max_actions]):
            if act.get("type") == "event_option":
                ev_id = str(act.get("event_id", ""))
                tag = str(act.get("tag", ""))
                text_key = str(act.get("text_key", ""))
                off = self.base_action_feat_dim
                _signed_hash_add(action_feats[idx], off, EVENT_HASH_DIM, f"EV:{ev_id}", 1.0)
                off += EVENT_HASH_DIM
                opt_sig = f"OPT:{ev_id}|{tag}|{text_key}"
                _signed_hash_add(action_feats[idx], off, OPTION_HASH_DIM, opt_sig, 1.0)
                off += OPTION_HASH_DIM
                action_feats[idx, off : off + EVENT_SEMANTIC_FLAGS] = _event_semantic_flags(tag, text_key)

        return base


def expand_macro_model_weights(
    old_ckpt_path: Path,
    new_encoder: SemanticThreeActMacroEncoder,
) -> tuple[Any, dict[str, int], dict[str, Any]]:
    """Zero-loss Net2Wider weight transfer from Stage 6 3-Act Macro checkpoint to Semantic 7C Macro."""
    from ..stage5.model import MacroCandidateActorCritic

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

            # state_enc.0.weight: [state_vec | r_pool(64) | p_pool(48)]
            if name == "state_enc.0.weight":
                new_w.zero_()
                new_w[:, :old_sdim].copy_(old_w[:, :old_sdim])
                tail_len = old_w.shape[1] - old_sdim
                assert new_w.shape[1] == new_sdim + tail_len
                new_w[:, new_sdim:].copy_(old_w[:, old_sdim:])
                continue

            # cand_enc.0.weight: [action_feats | card_emb(24) | relic_emb(24) | potion_emb(16)]
            if name == "cand_enc.0.weight":
                new_w.zero_()
                new_w[:, :old_adim].copy_(old_w[:, :old_adim])
                tail_len = old_w.shape[1] - old_adim
                assert new_w.shape[1] == new_adim + tail_len
                new_w[:, new_adim:].copy_(old_w[:, old_adim:])
                continue

            raise RuntimeError(f"Unhandled macro weight expansion mismatch for {name}: {old_w.shape} -> {new_w.shape}")

    new_model.load_state_dict(new_sd)
    return new_model, new_spec, old_cfg
