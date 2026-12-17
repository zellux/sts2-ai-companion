"""Arm F and F2 measure full games while PPO sees only the prefix up to a frozen goal."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from statistics import median_low
from math import sqrt
from random import Random

from .env import FullRunEnv, Transition
from .learning import Episode

FIRST_FIGHT = 0
VICTORY = -1
BOSS_ACT1 = -101
BOSS_ACT2 = -102
ARRIVE_ACT2 = -202
ARRIVE_ACT3 = -203
MIXED = -400  # Batch label only. A game always has exactly one concrete goal.
MULTI_HEAD = -500  # Batch label for F5: every full game supervises all 5 natural milestones.
MIX_GOALS = (BOSS_ACT1, ARRIVE_ACT2, BOSS_ACT2, ARRIVE_ACT3)
MILESTONE_GOALS = (BOSS_ACT1, ARRIVE_ACT2, BOSS_ACT2, ARRIVE_ACT3, VICTORY)
MILESTONE_NAMES = ("boss_act1", "arrive_act2", "boss_act2", "arrive_act3", "victory")


def milestone_weights(batches: list[dict], victory_min_weight: float = 0.25) -> list[float]:
    """Adaptive per-head advantage weights: sqrt(p*(1-p)) + decline, with a Victory floor."""
    if not 0.0 <= victory_min_weight < 1.0:
        raise ValueError("victory_min_weight must be in [0, 1)")
    raw = []
    specs = (
        ("boss_passes", 0),
        ("boss_arrivals", 1),
        ("boss_passes", 1),
        ("boss_arrivals", 2),
        ("wins", None),
    )
    for key, idx in specs:
        rates = [
            ((b[key][idx] if idx is not None else b[key]) + 1) / (b["size"] + 2)
            for b in batches[-10:]
        ]
        recent = rates[-5:] or [0.5]
        p = sum(recent) / len(recent)
        earlier = rates[:-5]
        decline = max(0.0, sum(earlier) / len(earlier) - p) if earlier else 0.0
        raw.append(sqrt(p * (1.0 - p)) + decline)
    total = sum(raw)
    weights = [w / total for w in raw]
    if victory_min_weight > 0.0 and weights[-1] < victory_min_weight:
        other_sum = sum(weights[:-1])
        scale = (1.0 - victory_min_weight) / other_sum if other_sum > 0 else 0.0
        weights = [w * scale for w in weights[:-1]] + [victory_min_weight]
    return weights


def mixed_assignment(batches: list[dict], size: int, seed: int) -> list[int]:
    """Use complete training outcomes, independent of the sampled prefix objective."""
    if size < len(MIX_GOALS):
        raise ValueError("mixed curriculum needs at least one game per goal")
    weights = []
    for key, index in (("boss_passes", 0), ("boss_arrivals", 1),
                       ("boss_passes", 1), ("boss_arrivals", 2)):
        rates = [(b[key][index] + 1) / (b["size"] + 2) for b in batches[-10:]]
        recent = rates[-5:] or [0.5]
        p = sum(recent) / len(recent)
        earlier = rates[:-5]
        decline = max(0., sum(earlier) / len(earlier) - p) if earlier else 0.
        weights.append(sqrt(p * (1 - p)) + decline)
    quotas = [(size - len(weights)) * w / sum(weights) for w in weights]
    counts = [1 + int(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: quotas[i] % 1, reverse=True)
    for i in order[:size - sum(counts)]:
        counts[i] += 1
    goals = [goal for goal, n in zip(MIX_GOALS, counts, strict=True) for _ in range(n)]
    Random(seed + len(batches)).shuffle(goals)
    return goals


def boss_goal(act: int) -> int:
    if act == 1:
        return BOSS_ACT1
    if act == 2:
        return BOSS_ACT2
    if act == 3:
        return VICTORY
    raise ValueError(f"unsupported boss act: {act}")


def boss_act(target: int) -> int | None:
    if target == BOSS_ACT1:
        return 1
    if target == BOSS_ACT2:
        return 2
    if target == VICTORY:
        return 3
    return None


def parse_target(spec: str) -> int:
    key = spec.strip().lower()
    named = {"first": FIRST_FIGHT, "boss1": BOSS_ACT1, "boss2": BOSS_ACT2, "victory": VICTORY}
    if key in named:
        return named[key]
    value = int(key)
    if value < 0 and value not in (VICTORY, BOSS_ACT1, BOSS_ACT2):
        raise ValueError(f"invalid target code: {spec}")
    return value


@dataclass
class Progress:
    reached: int = 0
    cleared: int = 0
    first_win: int | None = None
    hit: int | None = None
    victory_floor: int | None = None
    arrivals: list[int] = field(default_factory=list)
    passes: list[int] = field(default_factory=list)
    milestone_hits: list[int | None] = field(default_factory=lambda: [None] * len(MILESTONE_GOALS))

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
                act = before["act_index"] + 1
                if act not in self.passes:
                    self.passes.append(act)
        if phase == "victory":
            self.victory_floor = floor
        # Record first completion step for every natural milestone independently of target.
        milestone_done = (
            1 in self.passes or phase == "victory",
            2 in self.arrivals or phase == "victory",
            2 in self.passes or phase == "victory",
            3 in self.arrivals or phase == "victory",
            phase == "victory",
        )
        for i, done in enumerate(milestone_done):
            if done and self.milestone_hits[i] is None:
                self.milestone_hits[i] = step
        act_goal = boss_act(target)
        if target in (VICTORY, MULTI_HEAD):
            passed = False
        elif target in (ARRIVE_ACT2, ARRIVE_ACT3):
            passed = (-target - 200) in self.arrivals
        elif act_goal is not None:
            passed = act_goal in self.passes
        else:
            passed = self.first_win is not None and self.cleared >= target
        if self.hit is None and (passed or phase == "victory"):
            self.hit = step


class CurriculumEnv(FullRunEnv):
    def __init__(self, engine, max_steps, target, records):
        super().__init__(engine, max_steps)
        self.targets = target
        self.records = records

    def reset(self, seed):
        result = super().reset(seed)
        self.target = self.targets[seed] if isinstance(self.targets, dict) else self.targets
        self.progress = Progress(reached=result.state["total_floor"])
        self.records[seed] = self.progress
        return result

    def step(self, action):
        before = self.current.state
        result = super().step(action)
        self.progress.observe(before, result, self.steps, self.target)
        return result


def _victory_ceiling(records: list[Progress], victory_floor: int | None) -> int | None:
    ceilings = [p.victory_floor for p in records if p.victory_floor is not None]
    if victory_floor is not None:
        ceilings.append(victory_floor)
    return min(ceilings) if ceilings else None


def next_target(records: list[Progress], victory_floor: int | None = None) -> int:
    # Lower median of floors actually passed. Move one floor beyond a saturated median.
    floors = [p.cleared if p.first_win is not None else 0 for p in records]
    floor = median_low(floors)
    if not floor:
        return FIRST_FIGHT
    if sum(n >= floor for n in floors) * 10 >= 9 * len(floors):
        floor += 1
    # Only actual training victories establish a ceiling, never a nominal map length.
    ceiling = _victory_ceiling(records, victory_floor)
    return VICTORY if ceiling is not None and floor >= ceiling else floor


def next_target_boss_gate(
    records: list[Progress],
    current_target: int,
    victory_floor: int | None = None,
    *,
    boss_arrive_promote: float = 0.70,
    boss_pass_promote: float = 0.20,
    boss_exit: float = 0.50,
    floor_promote: float = 0.75,
    demote_below: float = 0.10,
) -> int:
    """Stateful floor curriculum with explicit Boss-kill gates and anti-rollback hysteresis."""
    total = len(records)
    if total == 0:
        return current_target
    floors = [p.cleared if p.first_win is not None else 0 for p in records]
    med_floor = median_low(floors)
    hit_rate = sum(p.hit is not None for p in records) / total
    ceiling = _victory_ceiling(records, victory_floor)
    arrive_rate = {act: sum(act in p.arrivals for p in records) / total for act in (1, 2, 3)}
    pass_rate = {act: sum(act in p.passes for p in records) / total for act in (1, 2, 3)}

    def cap_floor(floor: int) -> int:
        if floor <= 0:
            return FIRST_FIGHT
        return VICTORY if ceiling is not None and floor >= ceiling else floor

    def floor_from_median() -> int:
        floor = med_floor
        if not floor:
            return FIRST_FIGHT
        if sum(n >= floor for n in floors) / total >= floor_promote:
            floor += 1
        return cap_floor(floor)

    def boss_ahead(act: int, target_floor: int) -> bool:
        if target_floor <= 0:
            return True
        qualifying = [p for p in records if p.first_win is not None and p.cleared >= target_floor]
        if not qualifying:
            return pass_rate[act] < boss_exit
        return any(act not in p.passes for p in qualifying)

    cur_boss = boss_act(current_target)
    if cur_boss is not None:
        if current_target == VICTORY:
            if hit_rate >= demote_below or arrive_rate[3] >= boss_exit:
                return VICTORY
            return floor_from_median()
        # Explicit Act 1 or Act 2 Boss-kill gate.
        if pass_rate[cur_boss] >= boss_exit:
            for next_act in range(cur_boss + 1, 4):
                if pass_rate[next_act] >= boss_exit:
                    if next_act == 3:
                        return VICTORY
                    continue
                if arrive_rate[next_act] >= boss_arrive_promote or pass_rate[next_act] >= boss_pass_promote:
                    return boss_goal(next_act)
                break
            return floor_from_median()
        if pass_rate[cur_boss] >= demote_below or arrive_rate[cur_boss] >= boss_exit:
            return current_target
        return floor_from_median()

    # Ordinary floor (or first fight): check if the next unpassed Boss gate is ready.
    allow_hysteresis = hit_rate >= demote_below
    for act in (1, 2, 3):
        if allow_hysteresis and not boss_ahead(act, current_target):
            continue
        if pass_rate[act] >= boss_exit:
            continue
        if arrive_rate[act] >= boss_arrive_promote or pass_rate[act] >= boss_pass_promote:
            return boss_goal(act)
        break

    candidate = floor_from_median()
    if current_target > 0 and candidate != VICTORY:
        if hit_rate >= floor_promote:
            candidate = cap_floor(max(candidate, current_target + 1))
        elif allow_hysteresis:
            candidate = cap_floor(max(candidate, current_target))
    return candidate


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
