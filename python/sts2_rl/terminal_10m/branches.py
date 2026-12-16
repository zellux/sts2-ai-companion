"""Sample natural decision states and replay prefixes outside the PPO trajectory."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random

from .env import FullRunEnv, TrainingSeeds, Transition, legal_actions


def digest(state: dict) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Entry:
    offset: int
    prefix: list[int]
    fingerprint: str
    source_round: int


class CaptureEnv(FullRunEnv):
    """Reservoir of one non-forced decision per fresh run. Never inspect its outcome."""

    def __init__(self, engine, max_steps, candidates, rng):
        super().__init__(engine, max_steps)
        self.candidates = candidates
        self.rng = rng

    def reset(self, seed: str) -> Transition:
        self.seed = seed
        self.seen = 0
        return super().reset(seed)

    def step(self, action: int) -> Transition:
        result = super().step(action)
        if not result.done and len(legal_actions(result.state)) > 1:
            self.seen += 1
            if self.rng.randrange(self.seen) == 0:
                self.candidates[self.seed] = (self.steps, result.state)
        return result


class BranchEnv(FullRunEnv):
    def __init__(self, engine, max_steps, entries: dict[str, Entry], split: TrainingSeeds):
        super().__init__(engine, max_steps)
        self.entries = entries
        self.split = split

    def reset(self, seed: str) -> Transition:
        entry = self.entries[seed]
        if self.split.at(entry.offset) != seed or not entry.prefix:
            raise ValueError("invalid branch training seed or prefix")
        result = super().reset(seed)
        for action in entry.prefix:
            result = super().step(action)
        if result.done or digest(result.state) != entry.fingerprint:
            raise RuntimeError(f"branch replay mismatch for {seed}")
        return result


def select_entries(fresh: list[Entry], history: list[Entry], count: int, rng: random.Random):
    # Only fresh starts can enter the archive. Never recursively sample a branch.
    review = min(count // 2, len(history))
    return rng.sample(fresh, count - review) + rng.sample(history, review)


def collect(engines, encoder, model, device, *, first, size, step, history, groups, draws, max_steps,
            success_replay=False):
    from .learning import policy_episodes

    split = TrainingSeeds()
    rng = random.Random(12000 + step)
    candidates = {}
    envs = [CaptureEnv(e, max_steps, candidates, rng) for e in engines]
    seeds = [split.at(first + i) for i in range(size)]
    runs = policy_episodes(envs, encoder, seeds, model, device)
    fresh = []
    for i, episode in enumerate(runs):
        if episode.seed in candidates:
            length, state = candidates[episode.seed]
            prefix = [c.action for c in episode.choices[:length]]
            fresh.append(Entry(first + i, prefix, digest(state), step))
    archive = fresh
    sources = []
    if success_replay:
        from .success_replay import archive_wins, select
        archive = archive_wins(runs, first, step, FullRunEnv(engines[0], max_steps), split)
        selected, sources = select(fresh, history + archive, groups, rng)
    else:
        selected = select_entries(fresh, history, groups, rng)
    entries = {split.at(e.offset): e for e in selected}
    if len(entries) != groups:
        raise ValueError("duplicate branch seed")
    forks = [BranchEnv(e, max_steps, entries, split) for e in engines]
    continuations = policy_episodes(forks, encoder, list(entries) * draws, model, device)
    return runs, continuations, archive, selected, sources
