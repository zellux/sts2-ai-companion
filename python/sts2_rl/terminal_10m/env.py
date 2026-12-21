"""A full run is one episode across every combat and macro decision."""
from __future__ import annotations

from dataclasses import dataclass
import json
from operator import index
from typing import Any

from combat import Combat

from ..protocol import CONTRACTS_DIR
from ..stage6.protocol import STAGE6_SEEDS_PATH


class TrainingSeeds:
    def __init__(self, *, prefix: str | None = None, unbounded: bool = False) -> None:
        split = json.loads(STAGE6_SEEDS_PATH.read_text(encoding="utf-8"))
        self.prefix = split["train_prefix"] if prefix is None else prefix
        if not self.prefix:
            raise ValueError("training seed prefix must be non-empty")
        if self.prefix.upper().startswith(("QB1FULL", "QB1POOL")):
            raise ValueError("reserved Benchmark V1 seed prefix")
        self.count = split["train_seed_count"]
        self.unbounded = unbounded
        self.held_out = {seed.casefold() for seed in split["dev"] + split["test"]}
        self._milestone_held_out: set[str] = set()
        milestone_path = CONTRACTS_DIR / "terminal_10m_a0_milestone.json"
        if milestone_path.exists():
            milestone = json.loads(milestone_path.read_text(encoding="utf-8"))
            m_prefix = milestone["seed_prefix"]
            self._milestone_held_out = {f"{m_prefix}{i}".casefold() for i in range(milestone["seed_count"])}
            if self.prefix.casefold() == m_prefix.casefold():
                raise ValueError(f"training seed prefix {self.prefix} collides with milestone split")

    def at(self, offset: int) -> str:
        if offset < 0 or (not self.unbounded and offset >= self.count):
            raise ValueError(f"training seed offset {offset} is outside [0, {self.count})")
        seed = f"{self.prefix}{offset}"
        if seed.casefold() in self.held_out or seed.casefold() in self._milestone_held_out:
            raise ValueError(f"training seed {seed} overlaps the held-out split")
        return seed


def legal_actions(state: dict[str, Any]) -> list[dict[str, Any]]:
    decision = state["combat"] if state["phase"] == "combat" else state
    return decision.get("actions", [])


@dataclass(frozen=True)
class Transition:
    state: dict[str, Any]
    reward: float
    terminated: bool
    truncation: str | None

    @property
    def done(self) -> bool:
        return self.terminated or self.truncation is not None


class FullRunEnv:
    def __init__(self, engine: Combat, max_steps: int = 2500):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.swap_potions = False
        self.engine = engine
        self.max_steps = max_steps
        self.current: Transition | None = None
        self.steps = 0

    def reset(self, seed: str) -> Transition:
        self.steps = 0
        self.current = self._transition(
            self.engine.run_reset(seed, character="Ironclad", ascension=0, act1="Overgrowth",
                                  **({"swap_potions": True} if self.swap_potions else {}))
        )
        return self.current

    def step(self, action: int) -> Transition:
        if self.current is None or self.current.done:
            raise RuntimeError("reset before stepping")
        action = index(action)
        if not 0 <= action < len(legal_actions(self.current.state)):
            raise ValueError(f"illegal action index {action}")
        state = self.engine.run_step(action)
        self.steps += 1
        self.current = self._transition(state)
        return self.current

    def _transition(self, state: dict[str, Any]) -> Transition:
        phase = state["phase"]
        if phase in ("victory", "game_over"):
            return Transition(state, float(phase == "victory"), True, None)
        if phase in ("stopped", "unsupported"):
            return Transition(state, 0.0, False, phase)
        if not legal_actions(state):
            return Transition(state, 0.0, False, "no_legal_actions")
        if self.steps >= self.max_steps:
            return Transition(state, 0.0, False, "step_limit")
        return Transition(state, 0.0, False, None)
