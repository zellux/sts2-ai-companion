"""Tokenize the bridge's visible 7E combat and run observations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..stage2.encoder import Stage2Encoder
from ..stage2.protocol import load_stage2_protocol
from ..stage7_opt.protocol_7e import STAGE7E_PROTOCOL_PATH, Cycle5MacroEncoder
from . import history as events, instances, run_history
from .env import legal_actions
from .p0 import EXTRA, append_visible


@dataclass(frozen=True)
class Tokens:
    features: np.ndarray
    ids: tuple[np.ndarray, ...] = ()


Observation = dict[str, Tokens]


class RunEncoder:
    def __init__(self, *, p0: bool = False, history: bool = False, raw_cards: bool = False,
                 f6: bool = False, f8: bool = False, card_instances: bool = False,
                 remember_run: bool = False) -> None:
        self.remember_run = remember_run
        if remember_run and not f6:
            raise ValueError("run history requires F6 turn history")
        self.card_instances = card_instances
        if card_instances and not f6:
            raise ValueError("card instances require F6 turn history")
        self.f8 = f8
        if f8 and not f6:
            raise ValueError("F8 requires masked turn history")
        self.f6 = f6
        if f6:
            if p0:
                raise ValueError("F6 cannot use P0")
            history = raw_cards = True
        self.history = history
        self.raw_cards = raw_cards
        self.p0 = p0
        protocol = load_stage2_protocol(STAGE7E_PROTOCOL_PATH)
        self.combat = Stage2Encoder(protocol)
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
            "relic": (0, ("relic",)),
            "potion": (1, ("potion",)),
            "action": (self.combat.action_feat_dim + self.macro.action_feat_dim + 1,
                       ("card", "relic", "potion")),
        }

        if f8:
            from .relic_inputs import DISPLAY
            self.groups["relic"] = (DISPLAY, ("relic",))
        if history:
            action = self.groups.pop("action")
            self.groups["history"] = (events.WIDTH + (events.TIME if f6 else 0), ("card", "potion"))
            if f6:
                for name in events.SNAPSHOTS:
                    width, vocab = self.groups[name]
                    self.groups["turn_" + name] = (width + events.TIME + 1, vocab)
            self.groups["action"] = action

        if card_instances:
            for key in instances.GROUPS:
                width, vocab = self.groups[key]
                self.groups[key] = (width, (*vocab, "instance"))
        self.base_action_dim = self.groups["action"][0]
        if p0:
            for key, count in EXTRA.items():
                width, vocab = self.groups[key]
                self.groups[key] = (width + count, vocab)

    def advance(self, before, index, after, obs):
        if self.remember_run:
            run_history.advance(before, index, after)
        effects = events.advance(before, index, after, obs["action"], turn_obs=obs if self.f6 else None)
        if self.card_instances and before["phase"] == "combat" and after["phase"] == "combat":
            if "_events" in after:
                after["_card_instances"] = instances.visible_ids(before)[0]
        trace = after.pop("_damage", None)
        if self.f6 and trace is not None:
            return events.attack_outcome(before["combat"], index, after.get("combat") or {}, trace)
        return effects

    def encode(self, state: dict[str, Any]) -> Observation:
        actions = legal_actions(state)
        if not actions:
            raise ValueError("cannot encode a state without legal actions")

        is_combat = state["phase"] == "combat"
        # The ONNX teachers have fixed limits. The learner preserves every legal candidate.
        self.macro.max_actions = 0 if is_combat else len(actions)
        macro = self.macro.encode(state)
        run_features = np.append(macro["state_vec"], np.float32(is_combat))
        obs: Observation = {"run": Tokens(run_features[None, :])}
        for name in ("combat", "enemy", "hand", "pile"):
            width, vocab = self.groups[name]
            obs[name] = Tokens(np.empty((0, width), np.float32),
                               tuple(np.empty(0, np.int64) for _ in vocab))

        combat_width = self.combat.action_feat_dim
        features = np.zeros((len(actions), self.base_action_dim), dtype=np.float32)
        if is_combat:
            combat = state["combat"]
            self.combat.max_actions = len(actions)
            self.combat.max_hand = max(self.combat.protocol.max_hand, len(combat["hand"]))
            self.combat.max_enemies = max(self.combat.protocol.max_enemies, len(combat["enemies"]))
            enc = self.combat.encode(combat, validate=False)
            if self.raw_cards:
                # Preserve F5 column positions for migration, remove card-effect hints.
                enc["hand_feats"][:, 3:13] = 0
                enc["action_feats"][:, 11] = 0
                enc["action_feats"][:, 13:26] = 0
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
        if self.card_instances:
            if is_combat:
                _, hand_ids, action_ids = instances.visible_ids(state)
                tokens = obs["hand"]
                obs["hand"] = Tokens(tokens.features, (*tokens.ids, hand_ids))
            else:
                # The empty hand already has one ID vector per declared column.
                action_ids = np.zeros(len(actions), np.int64)
            tokens = obs["action"]
            obs["action"] = Tokens(tokens.features, (*tokens.ids, action_ids))
        protocol = self.combat.protocol
        relics = combat["relics"] if combat is not None else [r["kind"] for r in state["relics"]]
        relic_ids = np.asarray([protocol.relic_to_idx.get(kind, 1) for kind in relics], dtype=np.int64)
        if self.f8:
            from .relic_inputs import display_features
            visible = display_features(state, len(relics))
        else:
            visible = np.empty((len(relics), 0), np.float32)
        obs["relic"] = Tokens(visible, (relic_ids,))
        potions = (combat if combat is not None else state)["potions"]
        potion_ids = np.asarray([protocol.potion_to_idx.get(p["kind"], 1) for p in potions], dtype=np.int64)
        potion_slots = np.asarray([p["slot"] / 3.0 for p in potions], dtype=np.float32)
        obs["potion"] = Tokens(potion_slots[:, None], (potion_ids,))
        if self.p0:
            append_visible(obs, combat, actions)
        if self.history:
            obs["history"] = Tokens(*events.tokens(state, f6=self.f6, card_instances=self.card_instances))
        if self.f6:
            saved = events.frames(state, obs)
            now = combat["round"] if is_combat else 0
            for name in events.SNAPSHOTS:
                key = "turn_" + name
                obs[key] = Tokens(*events.snapshot_tokens(saved, now, name, *self.groups[key]))
        if self.remember_run:
            obs["run_history"] = Tokens(*run_history.tokens(state))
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
