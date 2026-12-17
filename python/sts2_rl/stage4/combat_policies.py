"""Combat policies pluggable into full Act 1 / multi-act runs."""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import onnxruntime as ort

import torch

from ..protocol import ROOT
from ..stage2.baselines import Stage2HeuristicPolicy
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage2.model import SetCandidateActorCritic
from ..stage2.protocol import STAGE2_PROTOCOL_PATH, load_stage2_protocol


def _should_mask_monster_potions(combat_state: dict[str, Any], hp_threshold: int = 35) -> bool:
    """In normal Monster rooms, save potions for Elites/Bosses unless player is in genuine danger."""
    if combat_state.get("room") != "Monster":
        return False
    if combat_state.get("status") != "play":
        return False
    player = combat_state["player"]
    hp = int(player["hp"])
    if hp <= hp_threshold:
        return False
    # Check if incoming unblocked damage threatens death or massive chunk (>= 45% current HP)
    incoming = 0
    for e in combat_state.get("enemies", []):
        if int(e["hp"]) <= 0:
            continue
        for intent in e.get("intents", []):
            atk = intent.get("attack")
            if atk is not None:
                incoming += int(atk[0]) * int(atk[1])
    unblocked = max(0, incoming - int(player["block"]))
    if unblocked >= hp or unblocked >= int(0.45 * hp):
        return False
    # Only mask potions if at least one non-potion legal action exists
    return any(a.get("type") != "potion" for a in combat_state.get("actions", []))


class RandomCombatPolicy:
    name = "random_combat"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def reset_episode(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def act(self, combat_state: dict[str, Any]) -> int:
        return self.rng.randrange(len(combat_state["actions"]))


class HeuristicCombatPolicy:
    name = "heuristic_combat"

    def __init__(self, seed: int = 0):
        self.inner = Stage2HeuristicPolicy()
        self.rng = np.random.default_rng(seed)

    def reset_episode(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, combat_state: dict[str, Any]) -> int:
        return self.inner.act(combat_state, None, self.rng)


class Stage2OnnxCombatPolicy:
    """Fast CPU ONNX Runtime wrapper for the Stage 2 SetCandidateActorCritic model."""

    name = "stage2_onnx_combat"

    def __init__(
        self,
        package_dir: Path = ROOT / "experiments" / "stage2_model_package",
        conserve_potions: bool = False,
        protocol_path: Path | None = None,
    ):
        manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
        if protocol_path is None and manifest.get("protocol_file"):
            cand = Path(manifest["protocol_file"])
            protocol_path = cand if cand.is_absolute() else (ROOT / cand)
            if not protocol_path.exists():
                protocol_path = package_dir / manifest["protocol_file"]
        self.protocol = load_stage2_protocol(protocol_path) if protocol_path is not None else load_stage2_protocol()
        self.protocol_path = protocol_path if protocol_path is not None else STAGE2_PROTOCOL_PATH
        self.encoder = Stage2Encoder(self.protocol)
        self.conserve_potions = conserve_potions
        onnx_path = package_dir / manifest["onnx_file"]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.fallback = Stage2HeuristicPolicy()
        self.fallback_rng = np.random.default_rng(0)
        self.fallback_count = 0
        self.total_decisions = 0

    def reset_episode(self, seed: int) -> None:
        pass

    def _can_encode(self, combat_state: dict[str, Any]) -> bool:
        if len(combat_state.get("enemies", [])) > self.protocol.max_enemies:
            return False
        if len(combat_state.get("hand", [])) > self.protocol.max_hand:
            return False
        acts = combat_state.get("actions", [])
        if not acts or len(acts) > self.protocol.max_actions:
            return False
        return True

    def encode_masked(self, combat_state: dict[str, Any]) -> dict[str, np.ndarray]:
        """Model inputs for one state, with the Monster-room potion mask when conserve_potions."""
        obs = self.encoder.encode(combat_state, validate=False)
        if self.conserve_potions and _should_mask_monster_potions(combat_state):
            mask = obs["action_mask"].copy()
            for idx, act in enumerate(combat_state.get("actions", [])):
                if act.get("type") == "potion":
                    mask[idx] = False
            if mask.any():
                obs["action_mask"] = mask
        return obs

    def row_dtype(self) -> np.dtype:
        """Packed layout of one Rust-encoded row (src/features.rs, CombatFeatures::write_to)."""
        e = self.encoder
        return np.dtype([
            ("global_feats", "<f4", (e.global_dim,)),
            ("enemy_feats", "<f4", (e.max_enemies, e.enemy_dim)),
            ("enemy_mask", "?", (e.max_enemies,)),
            ("hand_card_ids", "<i8", (e.max_hand,)),
            ("hand_feats", "<f4", (e.max_hand, e.hand_feat_dim)),
            ("hand_mask", "?", (e.max_hand,)),
            ("pile_counts", "<f4", (3, e.num_cards)),
            ("relic_ids", "<i8", (e.max_relics,)),
            ("potion_ids", "<i8", (e.max_potions,)),
            ("action_card_ids", "<i8", (e.max_actions,)),
            ("action_potion_ids", "<i8", (e.max_actions,)),
            ("action_feats", "<f4", (e.max_actions, e.action_feat_dim)),
            ("action_mask", "?", (e.max_actions,)),
        ])

    def attach_engine(self, eng) -> None:
        """Load the same protocol into the engine's Rust encoder (fast rollouts)."""
        self._rows_dtype = self.row_dtype()
        nbytes = eng.features_init(self.protocol_path)
        if nbytes != self._rows_dtype.itemsize:
            raise RuntimeError(f"Rust feature row is {nbytes} bytes, Python layout {self._rows_dtype.itemsize}")

    def decode_rows(self, buf: bytes) -> np.ndarray:
        return np.frombuffer(buf, dtype=self._rows_dtype)

    def act_rows(self, buf: bytes, rows: list[int], n_actions: list[int]) -> list[int]:
        """Greedy actions from Rust-encoded rows (already potion-masked by the engine), one ONNX call."""
        self.total_decisions += len(rows)
        arr = self.decode_rows(buf)[rows]
        _, probs, _ = self.session.run(None, {k: np.ascontiguousarray(arr[k]) for k in OBS_KEYS})
        return [int(np.argmax(probs[r][:n])) for r, n in enumerate(n_actions)]

    def infer(self, combat_state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float] | None:
        if not self._can_encode(combat_state):
            return None
        obs = self.encode_masked(combat_state)
        feed = {k: obs[k][None, :] for k in OBS_KEYS}
        logits, probs, val = self.session.run(None, feed)
        n = len(combat_state["actions"])
        return logits[0][:n], probs[0][:n], float(val[0])

    def act_batch(self, combat_states: list[dict[str, Any]]) -> list[int]:
        """Same choices as calling act() on each state in order, with one ONNX call."""
        out: list[int] = [0] * len(combat_states)
        obs_rows: list[dict[str, np.ndarray]] = []
        rows: list[int] = []
        for j, cs in enumerate(combat_states):
            self.total_decisions += 1
            if not self._can_encode(cs):
                self.fallback_count += 1
                out[j] = self.fallback.act(cs, None, self.fallback_rng)
                continue
            obs_rows.append(self.encode_masked(cs))
            rows.append(j)
        if rows:
            feed = {k: np.stack([o[k] for o in obs_rows], axis=0) for k in OBS_KEYS}
            _, probs, _ = self.session.run(None, feed)
            for r, j in enumerate(rows):
                out[j] = int(np.argmax(probs[r][: len(combat_states[j]["actions"])]))
        return out

    def infer_batch(self, combat_states: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched CPU ONNX inference for fast determinized search rollouts."""
        batch = [self.encoder.encode(st, validate=False) for st in combat_states]
        feed = {k: np.stack([b[k] for b in batch], axis=0) for k in OBS_KEYS}
        logits, probs, vals = self.session.run(None, feed)
        return logits, probs, vals

    def act(self, combat_state: dict[str, Any]) -> int:
        self.total_decisions += 1
        out = self.infer(combat_state)
        if out is None:
            self.fallback_count += 1
            return self.fallback.act(combat_state, None, self.fallback_rng)
        _, probs, _ = out
        return int(np.argmax(probs))


class Stage2TorchCombatPolicy:
    """PyTorch wrapper for any Stage 2 checkpoint (e.g. hp_penalty s2) for full-run ablations."""

    name = "stage2_torch_combat"

    def __init__(self, ckpt_path: Path, conserve_potions: bool = False):
        self.protocol = load_stage2_protocol()
        self.encoder = Stage2Encoder(self.protocol)
        self.conserve_potions = conserve_potions
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.model = SetCandidateActorCritic(
            self.encoder.tensor_spec(),
            state_hidden=int(cfg.get("state_hidden", 256)),
            cand_hidden=int(cfg.get("cand_hidden", 96)),
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.fallback = Stage2HeuristicPolicy()
        self.fallback_rng = np.random.default_rng(0)
        self.fallback_count = 0
        self.total_decisions = 0

    def reset_episode(self, seed: int) -> None:
        pass

    def _can_encode(self, combat_state: dict[str, Any]) -> bool:
        if len(combat_state.get("enemies", [])) > self.protocol.max_enemies:
            return False
        if len(combat_state.get("hand", [])) > self.protocol.max_hand:
            return False
        acts = combat_state.get("actions", [])
        return bool(acts) and len(acts) <= self.protocol.max_actions

    def act(self, combat_state: dict[str, Any]) -> int:
        self.total_decisions += 1
        if not self._can_encode(combat_state):
            self.fallback_count += 1
            return self.fallback.act(combat_state, None, self.fallback_rng)
        obs = self.encoder.encode(combat_state, validate=False)
        if self.conserve_potions and _should_mask_monster_potions(combat_state):
            mask = obs["action_mask"].copy()
            for idx, act in enumerate(combat_state.get("actions", [])):
                if act.get("type") == "potion":
                    mask[idx] = False
            if mask.any():
                obs["action_mask"] = mask
        with torch.no_grad():
            args = [torch.from_numpy(obs[k]).unsqueeze(0) for k in OBS_KEYS]
            logits, _ = self.model(*args)
            return int(torch.argmax(logits[0]).item())
