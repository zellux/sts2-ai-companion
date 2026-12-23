"""Replay the first 48 fixed starts per anchor level and measure deck composition."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import sys

import torch
import disagreement as d
import evaluate as ev
from sts2_rl.terminal_10m.env import legal_actions


@torch.inference_mode()
def play(job):
    level, offset = job
    rows = [dict(level=level, seed=i+offset, offers=[], decks={}) for i in range(16)]
    with ExitStack() as stack:
        envs = [stack.enter_context(ev.combat.Combat()) for _ in rows]
        states = {i: e.run_reset(f"F11FIX{offset+i:06}", ascension=level, swap_potions=True)
                  for i, e in enumerate(envs)}
        for _ in range(2500):
            if not states:
                break
            for state in states.values():
                ev.check(state, level)
            batch = ev.collate([ev.encoder.encode(s) for s in states.values()], ev.CPU)
            pi, values = ev.model(batch)
            if not torch.isfinite(pi.probs).all() or not torch.isfinite(values).all():
                raise ValueError("non-finite inference")
            for i, act in zip(list(states), pi.logits.argmax(-1).tolist(), strict=True):
                s, row = states[i], rows[i]
                stage = s["act_index"] + 1
                if s["phase"] == "combat" and s["combat"]["room"] == "Boss" and stage not in row["decks"]:
                    row["decks"][stage] = [c["kind"] for c in s["deck"]]
                if s["phase"] == "rewards":
                    actions = legal_actions(s)
                    choice = actions[act]
                    if choice["type"] in ("pick_card", "skip_reward", "card_alternative"):
                        cards = sorted({a["card"]["kind"] for a in actions if a["type"] == "pick_card"
                                        and a["reward_index"] == choice["reward_index"]})
                        if cards:
                            picked = choice["card"]["kind"] if choice["type"] == "pick_card" else None
                            row["offers"].append([stage, cards, picked])
                nxt = envs[i].run_step(act)
                ev.check(nxt, level)
                ev.encoder.advance(s, nxt, act)
                if nxt["phase"] in ("unsupported", "stopped"):
                    raise ValueError((level, offset+i, nxt["phase"]))
                if nxt["phase"] in ("victory", "game_over"):
                    row["win"] = nxt["phase"] == "victory"
                    del states[i]
                else:
                    states[i] = nxt
        if states:
            raise ValueError("truncated deck probe")
    return rows


if __name__ == "__main__":
    r = int(sys.argv[1])
    engine, digest = ev.f7.preflight()
    sha, model = d.weights(r, digest)
    jobs = [(level, i) for level in d.LEVELS for i in range(0, 48, 16)]
    with ProcessPoolExecutor(6, mp_context=ev.mp.get_context("spawn"), initializer=ev.init,
                             initargs=(engine, model)) as pool:
        rows = [row for group in pool.map(play, jobs) for row in group]
    panel = json.loads((ev.ROOT / f"eval-{r}.json").read_bytes())["levels"]
    for row in rows:
        result = panel[str(row["level"])]
        if row["seed"] in result["trunc"] or row["win"] != (row["seed"] in result["wins"]):
            raise ValueError("fixed replay mismatch")
    tmp = ev.ROOT / f"decks-{r}.tmp"
    tmp.write_text(json.dumps(dict(round=r, sha=sha, rows=rows)))
    tmp.replace(tmp.with_suffix(".json"))
