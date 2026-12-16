"""Arm F measures full games while PPO sees only the prefix up to a frozen goal."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from statistics import median_low

from .env import FullRunEnv, Transition
from .learning import Episode

FIRST_FIGHT = 0
VICTORY = -1


@dataclass
class Progress:
    reached: int = 0
    cleared: int = 0
    first_win: int | None = None
    hit: int | None = None
    victory_floor: int | None = None
    arrivals: list[int] = field(default_factory=list)
    passes: list[int] = field(default_factory=list)

    def observe(self, before, result: Transition, step: int, target: int):
        after = result.state
        phase = after["phase"]
        floor = after["total_floor"]
        self.reached = max(self.reached, floor)
        if phase == "combat" and after["combat"]["room"] == "Boss":
            act = after["act_index"] + 1
            if act not in self.arrivals:
                self.arrivals.append(act)
        if phase in ("stopped", "unsupported"):
            return
        # A map decision after a room, entry to a later floor, or Victory proves clearance.
        self.cleared = max(self.cleared, floor - 1)
        if phase in ("map", "victory"):
            self.cleared = max(self.cleared, floor)
        if before["phase"] == "combat" and phase not in ("combat", "game_over"):
            self.first_win = self.first_win or step
            self.cleared = max(self.cleared, before["total_floor"])
            if before["combat"]["room"] == "Boss":
                self.passes.append(before["act_index"] + 1)
        if phase == "victory":
            self.victory_floor = floor
        passed = target != VICTORY and self.first_win is not None and self.cleared >= target
        if self.hit is None and (passed or phase == "victory"):
            self.hit = step


class CurriculumEnv(FullRunEnv):
    def __init__(self, engine, max_steps, target, records):
        super().__init__(engine, max_steps)
        self.target = target
        self.records = records

    def reset(self, seed):
        result = super().reset(seed)
        self.progress = Progress(reached=result.state["total_floor"])
        self.records[seed] = self.progress
        return result

    def step(self, action):
        before = self.current.state
        result = super().step(action)
        self.progress.observe(before, result, self.steps, self.target)
        return result


def next_target(records: list[Progress], victory_floor: int | None = None) -> int:
    # Lower median of floors actually passed. Move one floor beyond a saturated median.
    floors = [p.cleared if p.first_win is not None else 0 for p in records]
    floor = median_low(floors)
    if not floor:
        return FIRST_FIGHT
    if sum(n >= floor for n in floors) * 10 >= 9 * len(floors):
        floor += 1
    # Only actual training victories establish a ceiling, never a nominal map length.
    ceilings = [p.victory_floor for p in records if p.victory_floor is not None]
    if victory_floor is not None:
        ceilings.append(victory_floor)
    return VICTORY if ceilings and floor >= min(ceilings) else floor


def training_prefix(run: Episode, progress: Progress) -> Episode:
    """Goal completion is terminal for PPO, even if the natural rollout later truncates."""
    if progress.hit is None:
        if run.end.reward:
            raise ValueError("Victory without a recorded goal")
        return run
    n = progress.hit
    if not 1 <= n <= len(run.choices):
        raise ValueError("goal outside rollout")
    return replace(run, observations=run.observations[:n], choices=run.choices[:n],
                   rewards=[0.0] * (n - 1) + [1.0], bootstrap=None,
                   end=Transition({"phase": "goal"}, 1.0, True, None))
