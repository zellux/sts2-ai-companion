"""Within-fight interventions for Cinder and Evil Eye at F5 tier 580."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from combat import Combat
from ..optim.it12_boss_search import predict
from . import checkpoint
from .env import legal_actions
from .evaluate_boss import sha256
from .factorial import setup
from .model import RunTransformer
from .observation import RunEncoder

ARMS = ["free", "cinder", "eye", "cinder_eye", "eye_cinder"]


def card(c, i):
    a = c["actions"][i]
    return c["hand"][a["slot"]] if a["type"] == "play" else {}


def opportunity(c, p):
    if c["status"] != "play":
        return None
    selected = []
    for name in ["Cinder", "EvilEye"]:
        ids = [i for i in range(len(p)) if card(c, i).get("kind") == name]
        if not ids:
            return None
        selected.append(max(ids, key=p.__getitem__))
    return selected if sum(card(c, i)["cost"] for i in selected) <= c["energy"] else None


def collect(envs, model, encoder, device):
    roots = {k: [] for k in envs}
    active = dict(envs)
    seen = set()
    while active:
        states = {k: e.current.state for k, e in active.items()}
        keys = [k for k, s in states.items() if len(legal_actions(s)) > 1]
        probs = predict([states[k] for k in keys], model, encoder, device)
        choices = {}
        for k, p in zip(keys, probs, strict=True):
            choices[k] = p.index(max(p))
            s = states[k]
            fight = (k, s["total_floor"])
            if s["phase"] == "combat" and fight not in seen and opportunity(s["combat"], p):
                seen.add(fight)
                slot = str(s["total_floor"])
                active[k].engine.run_save(slot)
                roots[k].append((slot, s, p))
        for k in states:
            if active[k].step(choices.get(k, 0)).done:
                del active[k]
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.out.exists() or args.count < 1:
        parser.error("need fresh output path and positive count")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    enc = RunEncoder()
    model = RunTransformer(enc)
    path = Path("target/terminal_10m_f5/tier-580.pt")
    checkpoint.load_weights(path, model)
    model.eval().to(device)
    with ExitStack() as stack:
        shared = [stack.enter_context(Combat()) for _ in range(3)]
        envs = {}
        for i in range(args.count):
            seed = f"F5GAMEPAIR{i}"
            block = setup([*shared, stack.enter_context(Combat())], seed, model, enc, device, "replace")
            if block is None:
                raise ValueError(seed)
            envs[seed] = block[-1]
        print("collecting", len(envs), flush=True)
        roots = collect(envs, model, enc, device)
        print("snapshots", sum(map(len, roots.values())), flush=True)
        report = dict(checkpoint=sha256(path), seeds=len(envs), arms=ARMS,
                      capped=[k for k, e in envs.items() if e.current.truncation], rows=[])
        for j in range(max(map(len, roots.values()))):
            batch = {k: (envs[k].engine, *v[j]) for k, v in roots.items() if j < len(v)}
            report["rows"].extend(compare(batch, model, enc, device))
            args.out.write_text(json.dumps(report) + "\n")
            print("processed", len(report["rows"]), flush=True)


def compare(batch, model, enc, device):
    rows, boards, follow = {}, {}, {}
    for k, (engine, slot, state, p) in batch.items():
        if engine.run_load(slot) != state:
            raise RuntimeError(f"snapshot mismatch {k} / {slot}")
        c = state["combat"]
        a, b = opportunity(c, p)
        top = p.index(max(p))
        moves = [top, a, b, a, b]
        # Clone the exact RNG state for evaluation. No hidden information enters the policy.
        snaps = engine.search_init(moves, worlds=1, source="run", perfect=True)
        if not all(snaps):
            raise RuntimeError("invalid first action")
        boards[k] = snaps
        incoming = sum(t["attack"][0] * t["attack"][1] for e in c["enemies"]
                       for t in e["intents"] if t["attack"])
        row = dict(seed=k, floor=state["total_floor"], turn=c["round"], room=c["room"],
                   hp=c["player"]["hp"], block=c["player"]["block"], attack=incoming,
                   hand=len(c["hand"]), first=card(c, top).get("kind", c["actions"][top]["type"]),
                   eye_exhausted=snaps[1]["exhaust_pile"].count("EvilEye") > c["exhaust_pile"].count("EvilEye"),
                   results=[{} for _ in ARMS])
        rows[k] = row
        for j, i in [(3, b), (4, a)]:
            snap = snaps[j]
            match = next((n for n, act in enumerate(snap["actions"]) if act["type"] == "play"
                          and act["card_id"] == c["actions"][i]["card_id"]
                          and act["target"] == c["actions"][i]["target"]), None)
            if match is not None and snap["round"] == c["round"]:
                follow[k, j] = match
        row["ce_legal"] = (k, 3) in follow
        row["ec_legal"] = (k, 4) in follow
        row["cinder_kill"] = snaps[1]["status"] == "won"
    for step in range(251):
        decisions = {}
        pending, states = [], []
        for k, snaps in boards.items():
            for j, snap in enumerate(snaps):
                r = rows[k]["results"][j]
                if "win" in r:
                    continue
                hp = max(0, snap["player"]["hp"])
                if snap["round"] != rows[k]["turn"] or snap["status"] != "play" and snap["status"] != "decision":
                    r.setdefault("turn_hp", hp)
                if snap["status"] in ("won", "lost"):
                    r.update(win=int(snap["status"] == "won"), hp=hp)
                    continue
                if not snap["actions"] or step == 250:
                    r.update(win=None, hp=None)
                    continue
                decisions.setdefault(k, [None] * len(ARMS))
                if step == 0 and (k, j) in follow:
                    decisions[k][j] = follow[k, j]
                else:
                    pending.append((k, j))
                    states.append(dict(batch[k][2], combat=snap))
        if not decisions:
            break
        for (k, j), p in zip(pending, predict(states, model, enc, device), strict=True):
            decisions[k][j] = p.index(max(p))
        for k, actions in decisions.items():
            if step == 0:
                rows[k]["natural_ce"] = (k, 3) in follow and actions[1] == follow[k, 3]
                rows[k]["natural_ec"] = (k, 4) in follow and actions[2] == follow[k, 4]
            updated = batch[k][0].search_step(actions)
            for j, i in enumerate(actions):
                if i is not None:
                    boards[k][j] = updated[j]
    return list(rows.values())


if __name__ == "__main__":
    main()
