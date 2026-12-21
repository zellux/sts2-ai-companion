"""Tokenize the bridge's visible 7E combat and run observations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..stage2.encoder import Stage2Encoder
from ..stage2.protocol import load_stage2_protocol
from ..stage7_opt.protocol_7e import STAGE7E_PROTOCOL_PATH, Cycle5MacroEncoder
from .env import legal_actions
from .identities import MONSTER_INDEX, STRIKES, visible_ids
from .inputs import Inputs
from . import visible_v4, visible_v5
from .p0 import EXTRA, append_visible


@dataclass(frozen=True)
class Tokens:
    features: np.ndarray
    ids: tuple[np.ndarray, ...] = ()


Observation = dict[str, Tokens]


class RunEncoder:
    def __init__(self, *, p0: bool = False, f6: bool = False, inputs_v2: bool | None = None,
                 guard=None, event_offers=False, v4=False, v5=False) -> None:
        self.v5 = v5
        v4 = v4 or v5
        if v4 and not event_offers:
            raise ValueError("v4 requires v3 event offers")
        self.v4 = v4
        self.guard = guard
        self.p0 = p0
        self.f6 = f6
        protocol = load_stage2_protocol(STAGE7E_PROTOCOL_PATH)
        if event_offers and (not f6 or inputs_v2 is False):
            raise ValueError("event offers require the F6 backbone and v2 base")
        self.inputs = Inputs(protocol, event_offers) if (f6 if inputs_v2 is None else inputs_v2) else None
        if self.inputs and p0:
            raise ValueError("P0 uses the historical input layout")
        self.combat = Stage2Encoder(protocol, per_hit_slippery=f6)
        if self.inputs:
            self.combat.target_indices.update(Self=protocol.target_type_to_idx["Self_"],
                                              Myself=protocol.target_type_to_idx["Self_"])
        self.macro = Cycle5MacroEncoder(protocol)
        self.vocab_sizes = {
            "card": self.combat.num_cards,
            "relic": self.combat.num_relics,
            "potion": self.combat.num_potions,
        }
        self.groups = {
            "run": (self.macro.state_dim + 1, ()),
            "combat": (self.combat.global_dim, ()),
            "enemy": (self.combat.enemy_dim + 1, ()),
            "hand": (self.combat.hand_feat_dim + 1, ("card",)),
            "pile": (self.combat.num_cards + 3, ()),
            "relic": (5 if f6 else 0, ("relic",)),
            "potion": (1, ("potion",)),
            "action": (self.combat.action_feat_dim + self.macro.action_feat_dim + 1,
                       ("card", "relic", "potion")),
        }

        if f6:
            self.strikes = np.zeros(self.combat.num_cards, np.int64)
            for kind in STRIKES:
                if kind in protocol.card_to_idx and not (self.inputs and kind in self.inputs.new_strikes):
                    self.strikes[protocol.card_to_idx[kind]] = 1
            for name, extra in (("enemy", ("monster",)), ("hand", ("strike", "instance")),
                                ("action", ("strike", "instance"))):
                width, vocab = self.groups[name]
                self.groups[name] = width, vocab + extra

        self.base_action_dim = self.groups["action"][0]
        if self.inputs:
            self.inputs.layout(self)
        self.snapshot_groups = self.groups.copy() if v4 else self.groups
        if v4:
            self.inputs.version = 5 if v5 else 4
            (visible_v5 if v5 else visible_v4).layout(self)
        if p0:
            for key, count in EXTRA.items():
                width, vocab = self.groups[key]
                self.groups[key] = (width + count, vocab)

    def advance(self, state, successor, action=None):
        if self.f6 and state["phase"] == successor["phase"] == "combat":
            successor["_card_instances"] = visible_ids(state, public_only=self.v5)[0]
            if self.v4 and not self.v5:
                visible_v4.advance(state, successor, action)
        if self.v5:
            visible_v5.advance(state, successor, action)

    def encode(self, state: dict[str, Any]) -> Observation:
        if self.guard is not None:
            self.guard(state)
        actions = legal_actions(state)
        if not actions:
            raise ValueError("cannot encode a state without legal actions")

        is_combat = state["phase"] == "combat"
        event_rows = []
        if self.inputs and self.inputs.version >= 3 and not is_combat:
            try:
                event_rows = list(self.inputs.event_rows(state))
            except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
                if self.guard is None:
                    raise
                self.guard.report(state, [f"event offer: {exc}"])
        # The ONNX teachers have fixed limits. The learner preserves every legal candidate.
        self.macro.max_actions = 0 if is_combat else len(actions)
        # The underlying claim/buy retains the usual price, reward and potion
        # embedding. Keep the bridge list intact for execution and PPO replay.
        macro_state = state
        if self.v5 and not is_combat and any(a["type"] == "swap_potion" for a in actions):
            macro_state = dict(state, actions=[
                dict(a, type=a["via"]) if a["type"] == "swap_potion" else a for a in actions
            ])
        macro = self.macro.encode(macro_state)
        run_features = np.append(macro["state_vec"], np.float32(is_combat))
        obs: Observation = {"run": Tokens(run_features[None, :])}
        for name in ("combat", "enemy", "hand", "pile"):
            width, vocab = self.snapshot_groups[name]
            obs[name] = Tokens(np.empty((0, width), np.float32),
                               tuple(np.empty(0, np.int64) for _ in vocab))

        combat_width = self.combat.action_feat_dim
        features = np.zeros((len(actions), self.base_action_dim), dtype=np.float32)
        if is_combat:
            combat = state["combat"]
            if self.f6:
                for action in actions:
                    if action["type"] == "play" and not action.get("preview"):
                        raise ValueError("F6 requires an engine preview for each play")
            self.combat.max_actions = len(actions)
            self.combat.max_hand = max(self.combat.protocol.max_hand, len(combat["hand"]))
            self.combat.max_enemies = max(self.combat.protocol.max_enemies, len(combat["enemies"]))
            enc = self.combat.encode(combat, validate=False)
            obs["combat"] = Tokens(enc["global_feats"][None, :])
            obs["pile"] = Tokens(np.concatenate((enc["pile_counts"], np.eye(3, dtype=np.float32)), axis=1))
            features[:, :combat_width] = enc["action_feats"]
            # Relative target positions distinguish mechanically identical enemies.
            targets = sorted(int(enemy["id"]) for enemy in combat["enemies"])
            ranks = {target: (i + 1) / len(targets) for i, target in enumerate(targets)}
            features[:, -1] = [ranks.get(a.get("target"), 0.0) for a in actions]
            enemies = enc["enemy_mask"]
            enemy_positions = np.zeros((len(enemies), 1), dtype=np.float32)
            enemy_positions[:len(targets), 0] = list(ranks.values())
            obs["enemy"] = Tokens(np.concatenate((enc["enemy_feats"], enemy_positions), axis=1)[enemies])
            hand = enc["hand_mask"]
            hand_positions = np.arange(len(hand), dtype=np.float32)[:, None] / 10.0
            obs["hand"] = Tokens(np.concatenate((enc["hand_feats"], hand_positions), axis=1)[hand],
                                 (enc["hand_card_ids"][hand],))
            relic_ids = np.zeros(len(actions), dtype=np.int64)
        else:
            combat = None
            enc = macro
            features[:, combat_width:-1] = enc["action_feats"]
            for i, action in enumerate(actions):
                position = action.get("slot", action.get("alt_index", action.get("index", 0)))
                features[i, -1] = position / 10.0
            relic_ids = enc["action_relic_ids"]

        obs["action"] = Tokens(features, (enc["action_card_ids"], relic_ids, enc["action_potion_ids"]))
        if self.f6:
            if is_combat:
                ordered = sorted(combat["enemies"], key=lambda enemy: int(enemy["id"]))
                kinds = np.asarray([MONSTER_INDEX[e["monster_id"]] for e in ordered if e["hp"] > 0], np.int64)
                obs["enemy"] = Tokens(obs["enemy"].features, (kinds,))
                _, hand_ids, action_ids = visible_ids(state, public_only=self.v5)
                hand_tokens = obs["hand"]
                obs["hand"] = Tokens(hand_tokens.features, (*hand_tokens.ids,
                                     self.strikes[hand_tokens.ids[0]], hand_ids))
            else:
                action_ids = np.zeros(len(actions), np.int64)
            tokens = obs["action"]
            obs["action"] = Tokens(features, (*tokens.ids, self.strikes[tokens.ids[0]], action_ids))
        protocol = self.combat.protocol
        relics = combat["relics"] if combat is not None else [r["kind"] for r in state["relics"]]
        relic_ids = np.asarray([protocol.relic_to_idx.get(kind, 1) for kind in relics], dtype=np.int64)
        visible = np.zeros((len(relics), self.groups["relic"][0]), np.float32)
        if self.f6:
            display = state.get("relic_display", [])
            if len(display) != len(relics):
                raise ValueError("F6 requires aligned relic display data from the run bridge")
            for i, (counter, status, melted) in enumerate(display):
                visible[i] = (counter is not None, (counter or 0) / 10,
                              status == "Active", status == "Disabled", melted)
        obs["relic"] = Tokens(visible, (relic_ids,))
        potions = (combat if combat is not None else state)["potions"]
        potion_ids = np.asarray([protocol.potion_to_idx.get(p["kind"], 1) for p in potions], dtype=np.int64)
        potion_slots = np.asarray([p["slot"] / 3.0 for p in potions], dtype=np.float32)
        obs["potion"] = Tokens(potion_slots[:, None], (potion_ids,))
        if self.inputs:
            self.inputs.append(obs, combat, actions, event_rows)
        if self.p0:
            append_visible(obs, combat, actions)
        if self.v4:
            try:
                if self.v5:
                    visible_v5.append(obs, state, combat, actions, protocol)
                else:
                    visible_v4.append(obs, combat, actions, protocol)
            except (KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
                if self.guard:
                    self.guard.report(state, [f"v{self.inputs.version}: {exc}"])
                raise
        return obs


@dataclass(frozen=True)
class TokenBatch:
    features: torch.Tensor
    ids: tuple[torch.Tensor, ...]
    mask: torch.Tensor


def collate(observations: list[Observation], device: torch.device) -> dict[str, TokenBatch]:
    """Pad each group to the largest token count in this minibatch."""
    def transfer(array: np.ndarray) -> torch.Tensor:
        # The model consumes these tensors on the same stream. Each array is
        # fresh and never mutated after enqueueing its copy.
        return torch.from_numpy(array).to(device, non_blocking=True)

    batch = {}
    for name, first in observations[0].items():
        groups = [obs[name] for obs in observations]
        sizes = [len(group.features) for group in groups]
        length = max(sizes)
        shape = (len(groups), length)
        width = first.features.shape[-1]
        if min(sizes) == length:
            # Common for run, combat and pile. A zero-length group is valid.
            features = np.asarray([group.features for group in groups], dtype=np.float32)
            ids = tuple(np.asarray(column, dtype=np.int64)
                        for column in zip(*(group.ids for group in groups), strict=True))
            mask = np.ones(shape, dtype=bool)
        else:
            features = np.zeros((*shape, width), dtype=np.float32)
            ids = tuple(np.zeros(shape, dtype=np.int64) for _ in first.ids)
            mask = np.arange(length) < np.asarray(sizes)[:, None]
            for i, (group, size) in enumerate(zip(groups, sizes, strict=True)):
                if width:
                    features[i, :size] = group.features
                for padded, actual in zip(ids, group.ids, strict=True):
                    padded[i, :size] = actual
        batch[name] = TokenBatch(transfer(features), tuple(map(transfer, ids)), transfer(mask))
    return batch
