"""Replay complete trajectories and measure end-to-end sampling including JSON."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import time

from combat import Combat


def run(env, seed):
    rng = random.Random(seed)
    state = env.reset(seed, seed % 16)
    digest = hashlib.sha256()
    for n in range(501):
        digest.update(json.dumps(state, sort_keys=True).encode())
        if state["status"] in ("won", "lost"):
            assert not state["actions"]
            return digest.hexdigest(), n, state["status"]
        assert state["actions"]
        index = rng.randrange(len(state["actions"]))
        digest.update(str(index).encode())
        state = env.step(index)
    raise RuntimeError(f"step limit exceeded for seed {seed}")


def batch(seeds):
    with Combat() as env:
        return {seed: run(env, seed) for seed in seeds}


def check():
    with Combat() as env:
        s = env.reset(0)
        assert len(s["deck"]) == 10 and s["relics"] == ["BurningBlood"]
        deck = ["StrikeIronclad"] * 6
        s = env.reset(0, hp=45, deck=deck, no_relic=True)
        assert s["deck"] == deck and not s["relics"] and s["player"]["hp"] == 45
        assert all(c["kind"] == "StrikeIronclad" for c in s["hand"])
        try:
            env.step(len(s["actions"]))
        except ValueError as e:
            assert "illegal action" in str(e)
        else:
            raise AssertionError("accepted invalid action")
        action = s["actions"][0]
        assert action["slot"] == 0 and action["target"] == s["enemies"][0]["id"]
        after = env.step(0)
        assert after["energy"] == 2 and len(after["hand"]) == 4
        assert after["enemies"][0]["hp"] < s["enemies"][0]["hp"]

    reference = None
    for workers in (1, 1, 4):
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            groups = pool.map(batch, [range(i, 100, workers) for i in range(workers)])
            results = {k: v for group in groups for k, v in group.items()}
        elapsed = time.perf_counter() - start
        if reference is not None:
            assert results == reference, "trajectory mismatch"
        reference = results
        steps = sum(n for _, n, _ in results.values())
        wins = sum(outcome == "won" for _, _, outcome in results.values())
        print(f"{workers} engines: {wins}/100 wins, {steps} steps, {steps/elapsed:.0f} steps/s")


if __name__ == "__main__":
    check()
