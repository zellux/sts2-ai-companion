"""Paired greedy A0 dev runs with altered current-act Boss information before arrival."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random

import torch

from combat import Combat
from ..stage6.protocol import ALL_BOSS_IDS
from . import checkpoint
from .env import FullRunEnv, legal_actions
from .evaluate import load_split
from .model import RunTransformer
from .observation import RunEncoder, collate


def alternatives(seed, state):
    # FullRunEnv fixes Act 1 to Overgrowth. Exclude Underdocks.
    act = state["act_index"]
    start = (1, 7, 10)[act]
    choices = list(ALL_BOSS_IDS[start:start + 3])
    choices.remove(state["boss_id"])
    return ["__UNKNOWN__", random.Random(f"{seed}/{act}").choice(choices)]


def card_choice(action):
    return action["type"] in ("pick_card", "card_alternative") or (
        action["type"] == "skip_reward" and action.get("reward_kind") == "card"
    )


@torch.inference_mode()
def evaluate(envs, seeds, model, encoder, device, arm):
    rows = [dict(seed=seed, arrivals=[], clears=0, probes=[]) for seed in seeds]
    transitions = [env.reset(seed) for env, seed in zip(envs, seeds, strict=True)]
    while True:
        batch, pending = [], []
        for i, transition in enumerate(transitions):
            if transition.done:
                continue
            state = transition.state
            row = rows[i]
            act = state["act_index"]
            if state["phase"] == "combat" and state["combat"]["room"] == "Boss":
                if act not in row["arrivals"]:
                    row["arrivals"].append(act)
            actions = legal_actions(state)
            if len(actions) == 1:
                transitions[i] = envs[i].step(0)
                continue
            ids = [state["boss_id"]]
            if act not in row["arrivals"]:
                if arm:
                    ids = [alternatives(seeds[i], state)[arm - 1]]
                elif state["phase"] == "rewards" and any(map(card_choice, actions)):
                    ids.extend(alternatives(seeds[i], state))
            pending.append((i, len(batch), len(ids)))
            batch.extend(encoder.encode(dict(state, boss_id=boss)) for boss in ids)
        if not pending:
            if all(t.done for t in transitions):
                break
            continue
        policy, _ = model(collate(batch, device))
        picks = policy.logits.argmax(-1).tolist()
        for i, offset, count in pending:
            choice = picks[offset]
            if count == 3:
                state = transitions[i].state
                actions = legal_actions(state)
                if card_choice(actions[choice]):
                    rows[i]["probes"].append([state["act_index"], *[
                        "same" if p == choice else ("changed" if card_choice(actions[p]) else "other")
                        for p in picks[offset + 1:offset + 3]
                    ]])
            transitions[i] = envs[i].step(choice)
    for row, t in zip(rows, transitions, strict=True):
        row["end"] = t.truncation or t.state["phase"]
        row["clears"] = 3 if row["end"] == "victory" else t.state["act_index"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = RunEncoder()
    model = RunTransformer(encoder)
    checkpoint.load_weights(args.weights, model)
    device = torch.device(args.device)
    model.eval().to(device)
    seeds, _ = load_split("dev")
    report = dict(weights=str(args.weights), sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest())
    with ExitStack() as stack:
        envs = [FullRunEnv(stack.enter_context(Combat())) for _ in seeds]
        for arm, name in enumerate(("real", "hidden", "wrong")):
            rows = evaluate(envs, seeds, model, encoder, device, arm)
            report[name] = rows
            print(name, [sum(r["clears"] > a for r in rows) for a in range(3)], flush=True)
            args.out.write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
