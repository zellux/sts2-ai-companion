"""Arm E samples decision points from its own full training victories."""
from __future__ import annotations

from dataclasses import dataclass
import random

from .branches import Entry, digest
from .env import FullRunEnv, TrainingSeeds, legal_actions


@dataclass(frozen=True)
class WinPath:
    offset: int
    source_round: int
    actions: list[int]
    # Index d-1 stores the state after d actions. Forced and terminal states are ineligible.
    fingerprints: list[str | None]

    def sample(self, rng: random.Random) -> Entry:
        depth = rng.choice([i for i, fp in enumerate(self.fingerprints, 1) if fp])
        return Entry(self.offset, self.actions[:depth], self.fingerprints[depth - 1], self.source_round)


def archive_wins(runs, first, step, env: FullRunEnv, split: TrainingSeeds) -> list[WinPath]:
    paths = []
    for i, run in enumerate(runs):
        if run.seed != split.at(first + i):
            raise ValueError("full run outside current training batch")
        if not run.end.terminated or run.end.state["phase"] != "victory":
            continue
        actions = [c.action for c in run.choices]
        result = env.reset(run.seed)
        points = []
        for action in actions:
            result = env.step(action)
            eligible = not result.done and len(legal_actions(result.state)) > 1
            points.append(digest(result.state) if eligible else None)
        if not result.terminated or result.state["phase"] != "victory":
            raise RuntimeError("winning trajectory failed verification")
        paths.append(WinPath(first + i, step, actions, points))
    return paths


def select(fresh: list[Entry], pool: list[WinPath], count: int, rng: random.Random):
    # Draw ordinary starts before consulting outcomes. Use each seed at most once per round.
    ordinary = rng.sample(fresh, count // 2)
    used = {e.offset for e in ordinary}
    available = [w for w in pool if w.offset not in used and any(w.fingerprints)]
    paths = rng.sample(available, min(count - len(ordinary), len(available)))
    wins = [w.sample(rng) for w in paths]
    used.update(e.offset for e in wins)
    fallback = rng.sample([e for e in fresh if e.offset not in used], count - len(ordinary) - len(wins))
    sources = ["ordinary"] * len(ordinary) + ["success"] * len(wins) + ["fallback"] * len(fallback)
    return ordinary + wins + fallback, sources


def summarize_groups(selected, sources, groups):
    stats = {}
    for label in ("ordinary", "success", "fallback"):
        stats[label] = dict(groups=0, all_loss=0, mixed=0, all_win=0, incomplete=0,
                            wins=0, truncations=0, replay_steps=0, suffix_steps=0)
    for entry, source, group in zip(selected, sources, groups, strict=True):
        row = stats[source]
        wins = sum(e.end.state["phase"] == "victory" for e in group)
        losses = sum(e.end.state["phase"] == "game_over" for e in group)
        outcome = ("mixed" if wins and losses else "all_win" if wins == len(group)
                   else "all_loss" if losses == len(group) else "incomplete")
        row[outcome] += 1
        row["groups"] += 1
        row["wins"] += wins
        row["truncations"] += len(group) - wins - losses
        row["replay_steps"] += len(entry.prefix) * len(group)
        row["suffix_steps"] += sum(len(e.choices) for e in group)
    return stats
