"""Shared protocol contract loader, snapshot validation, and fixed seed splits."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = ROOT / "contracts"
PROTOCOL_PATH = CONTRACTS_DIR / "combat_protocol.json"
SEEDS_PATH = CONTRACTS_DIR / "seeds.json"


class ProtocolError(ValueError):
    """Raised when a snapshot violates the decision protocol (e.g. overflow or empty actions)."""


@dataclass(frozen=True)
class CombatProtocol:
    raw: dict[str, Any]
    protocol_version: str
    game_version: str
    max_enemies: int
    max_actions: int
    max_steps: int
    seen_encounters: tuple[str, ...]
    unseen_encounters: tuple[str, ...]
    sanity_encounters: tuple[str, ...]
    card_to_idx: dict[str, int]
    card_type_to_idx: dict[str, int]
    power_to_idx: dict[str, int]
    intent_to_idx: dict[str, int]
    relic_to_idx: dict[str, int]
    card_base_stats: dict[str, dict[str, int]]
    norm: dict[str, float]


def load_protocol(path: Path = PROTOCOL_PATH) -> CombatProtocol:
    raw = json.loads(path.read_text(encoding="utf-8"))
    vocab = raw["vocab"]
    return CombatProtocol(
        raw=raw,
        protocol_version=raw["protocol_version"],
        game_version=raw["game_version"],
        max_enemies=int(raw["limits"]["max_enemies"]),
        max_actions=int(raw["limits"]["max_actions"]),
        max_steps=int(raw["limits"]["max_steps"]),
        seen_encounters=tuple(raw["encounters"]["seen"]),
        unseen_encounters=tuple(raw["encounters"]["unseen"]),
        sanity_encounters=tuple(raw["encounters"]["sanity_small"]),
        card_to_idx={k: i for i, k in enumerate(vocab["cards"])},
        card_type_to_idx={k: i for i, k in enumerate(vocab["card_types"])},
        power_to_idx={k: i for i, k in enumerate(vocab["powers"])},
        intent_to_idx={k: i for i, k in enumerate(vocab["intents"])},
        relic_to_idx={k: i for i, k in enumerate(vocab["relics"])},
        card_base_stats=raw["card_base_stats"],
        norm={k: float(v) for k, v in raw["normalization"].items()},
    )


def validate_snapshot(state: dict[str, Any], protocol: CombatProtocol) -> None:
    """Strictly enforce protocol invariants; never silently truncate candidates or enemies."""
    if state.get("protocol_version") != protocol.protocol_version:
        raise ProtocolError(
            f"protocol mismatch: got {state.get('protocol_version')!r}, "
            f"expected {protocol.protocol_version!r}"
        )
    if state.get("game_version") != protocol.game_version:
        raise ProtocolError(
            f"game_version mismatch: got {state.get('game_version')!r}, "
            f"expected {protocol.game_version!r}"
        )
    enemies = state.get("enemies", [])
    if len(enemies) > protocol.max_enemies:
        raise ProtocolError(
            f"enemy count {len(enemies)} exceeds max_enemies={protocol.max_enemies}"
        )
    status = state.get("status")
    actions = state.get("actions", [])
    if status == "play":
        if not actions:
            raise ProtocolError("non-terminal snapshot has empty candidate action list")
        if len(actions) > protocol.max_actions:
            raise ProtocolError(
                f"candidate action count {len(actions)} exceeds max_actions={protocol.max_actions}"
            )
        for idx, act in enumerate(actions):
            if act.get("type") not in ("play", "end"):
                raise ProtocolError(f"unsupported action type at index {idx}: {act!r}")
    elif status in ("won", "lost"):
        if actions:
            raise ProtocolError(f"terminal snapshot ({status}) must have empty actions")
    else:
        raise ProtocolError(f"unknown status: {status!r}")


def build_default_seeds(protocol: CombatProtocol) -> dict[str, Any]:
    """Build deterministic, mutually-exclusive seed splits matching M1/M2 requirements."""
    def make_split(start_seed: int, count: int, encounters: tuple[str, ...]) -> list[dict[str, Any]]:
        return [
            {
                "seed": start_seed + i,
                "encounter": encounters[i % len(encounters)],
            }
            for i in range(count)
        ]

    return {
        "protocol_version": protocol.protocol_version,
        "game_version": protocol.game_version,
        "train": {
            "seed_min": 10000,
            "seed_max": 1000000,
            "encounters": list(protocol.seen_encounters),
        },
        "sanity_small": make_split(500, 100, protocol.sanity_encounters),
        "dev": make_split(1000, 200, protocol.seen_encounters),
        "test": make_split(2000, 500, protocol.seen_encounters),
        "unseen_encounters": make_split(3000, 300, protocol.unseen_encounters),
    }


def load_seeds(path: Path = SEEDS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
