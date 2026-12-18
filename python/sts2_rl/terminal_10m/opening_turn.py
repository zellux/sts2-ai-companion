"""Replay unaltered first fights against a single attacking enemy."""
import json
from contextlib import ExitStack
from pathlib import Path
import random

import torch

from combat import Combat
from . import checkpoint
from .env import legal_actions
from .model import RunTransformer
from .observation import RunEncoder, collate


def opening(engine, seed):
    state = engine.run_reset(seed)
    for phase in ("ancient", "map"):
        if state["phase"] != phase:
            return state
        state = engine.run_step(0)
    return state


def eligible(state):
    fight = state.get("combat", {})
    if len(fight.get("enemies", [])) != 1 or fight["round"] != 1:
        return False
    enemy = fight["enemies"][0]
    plays = [a["preview"] for a in legal_actions(state) if a["type"] == "play"]
    return (any(i.get("attack") for i in enemy["intents"])
            and any(p["damage"] for p in plays) and any(p["block"] for p in plays))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    enc = RunEncoder()
    models = {}
    for r in (300, 900, 1220, 1700, 1757):
        model = RunTransformer(enc, num_value_heads=5).eval()
        checkpoint.load_weights(Path(f"target/terminal_10m_f5/tier-{r:03}.pt"), model)
        models[r] = model
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(32)]
        keys = []
        for n in range(50000, 52000):
            seed = f"FBEHAV{n}"
            if eligible(opening(engines[0], seed)):
                keys.append(seed)
            if len(keys) == 192:
                break
        assert len(keys) == 192
        for start in range(0, len(keys), len(engines)):
            seeds = keys[start:start + len(engines)]
            initial = [opening(e, k) for e, k in zip(engines, seeds, strict=True)]
            for r, model in models.items():
                states = {i: opening(e, seeds[i]) for i, e in enumerate(engines)}
                assert list(states.values()) == initial
                rng = [random.Random("turn-" + k) for k in seeds]
                blocks = [[] for k in seeds]
                after = {}
                for step in range(512):
                    if not states:
                        break
                    obs = collate([enc.encode(s) for s in states.values()], torch.device("cpu"))
                    for i, p in zip(list(states), model(obs)[0].probs.tolist(), strict=True):
                        actions = legal_actions(states[i])
                        j = rng[i].choices(range(len(actions)), weights=p[:len(actions)])[0]
                        a = actions[j]
                        if states[i]["combat"]["round"] == 1:
                            blocks[i].append(a.get("preview", {}).get("block", 0) if a["type"] == "play" else 0)
                        state = engines[i].run_step(j)
                        if state["phase"] != "combat":
                            print(json.dumps([r, seeds[i], blocks[i], step + 1, initial[i]["hp"] - state["hp"],
                                              state["phase"], states[i]["combat"]["round"]]))
                            after[i] = state
                            del states[i]
                        else:
                            states[i] = state
                assert not states
                if r in (900, 1757):
                    finish_act(engines, seeds, after, r, enc, models[1757])


def finish_act(engines, seeds, states, opener, enc, model):
    """Restart matched sampling streams at the first reward in both arms."""
    rng = [random.Random("after-" + k) for k in seeds]
    entry = {}
    for step in range(1200):
        if not states:
            break
        obs = collate([enc.encode(s) for s in states.values()], torch.device("cpu"))
        for i, p in zip(list(states), model(obs)[0].probs.tolist(), strict=True):
            actions = legal_actions(states[i])
            j = rng[i].choices(range(len(actions)), weights=p[:len(actions)])[0]
            state = engines[i].run_step(j)
            if state["phase"] == "combat" and state["combat"]["room"] == "Boss":
                entry.setdefault(i, state["hp"])
            if state["act_index"] > 0 or state["phase"] == "game_over":
                print(json.dumps(["act", opener, seeds[i], entry.get(i), int(state["act_index"] > 0)]))
                del states[i]
            else:
                states[i] = state
    assert not states


if __name__ == "__main__":
    main()
