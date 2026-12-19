"""Fit disposable linear readouts on frozen F6 action tokens in a separate process."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import torch

from combat import Combat
from .curve import write
from .history import DAMAGE_SCALES
from .model import RunTransformer
from .observation import Observation, RunEncoder, collate


FIT = ("CEREMONIAL_BEAST_BOSS", "CUBEX_CONSTRUCT_NORMAL", "MAWLER_NORMAL",
       "RUBY_RAIDERS_NORMAL", "SLITHERING_STRANGLER_NORMAL", "VINE_SHAMBLER_NORMAL")
HOLDOUT = ("SHRINKER_BEETLE_WEAK", "VANTOM_BOSS", "NIBBITS_NORMAL", "BYGONE_EFFIGY_ELITE")
CARDS = ("TwinStrike", "Dismantle", "StrikeIronclad", "Bash", "Thrash", "Spite",
         "Rampage", "Hemokinesis", "IronWave", "BodySlam", "Anger", "Uppercut")


@dataclass
class Sample:
    obs: Observation
    index: int
    card: str
    seed: int
    encounter: str
    block: int
    repeated: bool
    targets: tuple[int, int, int, int]


def collect(encoder, encounters, start, count):
    """Fixed, checkpoint-independent trajectories without relics."""
    rows = []
    with Combat() as engine:
        for seed in range(start, start + count):
            rng = random.Random(seed)
            encounter = encounters[(seed - start) % len(encounters)]
            pool = rng.sample(CARDS, 6)
            deck = [c + rng.choice(("", "+")) for c in pool + pool[:2]]
            deck += ["DefendIronclad", "Bloodletting"]
            combat = engine.reset(seed, encounter, deck=deck, no_relic=True, trace_damage=True)
            state = dict(phase="combat", act_index=0, act_floor=0, total_floor=0, gold=99,
                         hp=80, max_hp=80, deck=[], potions=[], relics=[], combat=combat)
            played = set()
            for _ in range(32):
                if combat["status"] != "play" or not combat["enemies"]:
                    break
                choices = [i for i, a in enumerate(combat["actions"]) if a["type"] == "play"]
                index = rng.choice(choices) if choices else next(
                    i for i, a in enumerate(combat["actions"]) if a["type"] == "end")
                action = combat["actions"][index]
                obs = encoder.encode(state)
                after = engine.step(index)
                events = after.pop("damage_events")
                enemy = next((e for e in combat["enemies"] if e["id"] == action.get("target")), None)
                if (enemy is not None and after["round"] == combat["round"]
                        and after["status"] in ("play", "won")):
                    card = combat["hand"][action["slot"]]
                    if card["card_type"] == "Attack":
                        hits = [e for e in events if e["receiver"] == enemy["id"]]
                        remaining = next((e["hp"] for e in after["enemies"] if e["id"] == enemy["id"]), None)
                        if remaining is not None or sum(h["hp_lost"] for h in hits) >= enemy["hp"]:
                            lost = max(0, enemy["hp"] - max(0, remaining or 0))
                            name = card["kind"] + ("+" if card["upgraded"] else "")
                            rows.append(Sample(obs, index, name, seed, encounter, enemy["block"],
                                               card["kind"] in played,
                                               (lost, sum(h["blocked"] for h in hits), len(hits),
                                                int(lost >= enemy["hp"]))))
                        played.add(card["kind"])
                nxt = dict(state, combat=after, hp=after["player"]["hp"])
                encoder.advance(state, index, nxt, obs)
                state, combat = nxt, after
    return rows


@torch.no_grad()
def embeddings(model, rows, device):
    """Capture only the selected pre-action token, then release all hooks."""
    outputs = {}
    with ExitStack() as hooks:
        def capture(name):
            def save(module, args, out):
                outputs.setdefault(name, []).append(out[batch_ids, positions].detach().cpu())
            return save

        for i, block in enumerate(model.blocks, 1):
            hooks.callback(block.register_forward_hook(capture(f"block_{i}")).remove)
        hooks.callback(model.norm.register_forward_hook(capture("final")).remove)
        for start in range(0, len(rows), 64):
            chunk = rows[start:start + 64]
            batch = collate([r.obs for r in chunk], device)
            batch_ids = torch.arange(len(chunk), device=device)
            positions = torch.tensor([r.index for r in chunk], device=device) - batch["action"].mask.size(1)
            model(batch)
    return {name: torch.cat(parts) for name, parts in outputs.items()}


@torch.no_grad()
def predict(x, y, n):
    """Standardize on fit rows only. Solve ridge with an unpenalized intercept."""
    x, y = x.double(), y[:n].double()
    x = (x - x[:n].mean(0)) / x[:n].std(0, correction=0).clamp_min(1e-6)
    gram = x[:n].T @ x[:n]
    gram.diagonal().add_(0.01 * n)
    w = torch.linalg.solve(gram, x[:n].T @ (y - y.mean(0)))
    return x[n:] @ w + y.mean(0)


def metrics(pred, y):
    error = (pred[:, :3] - y[:, :3]).abs().mean(0)
    return dict(hp_mae=error[0].item(), blocked_mae=error[1].item(), hits_mae=error[2].item(),
                lethal_brier=(pred[:, 3].clamp(0, 1) - y[:, 3]).square().mean().item())


def evaluate(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["settings"]["arm"] not in ("F6", "F7", "F8", "F9", "F10"):
        raise ValueError("expected F6 through F10 checkpoint")
    encoder = RunEncoder(f6=True, f8=payload["settings"]["arm"] in ("F8", "F9", "F10"),
                         remember_run=payload["settings"].get("remember_run", False),
                         card_instances=payload["settings"].get("card_instances", False))
    damage_head = bool(payload["settings"].get("aux_coef"))
    model = RunTransformer(encoder, num_value_heads=5, value_logits=True, damage_head=damage_head,
                           printed_attacks=payload["settings"].get("printed_attacks", False))
    model.load_state_dict(payload["model"])
    model.requires_grad_(False).eval().to(device)
    train = collect(encoder, FIT, 10000, 144)
    test = collect(encoder, HOLDOUT, 20000, 64)
    rows = train + test
    x = embeddings(model, rows, device)
    names = sorted({r.card for r in train})
    x["card_upgrade"] = torch.tensor([[float(r.card == k) for k in names] for r in rows])
    y = torch.tensor([r.targets for r in rows], dtype=torch.float64)
    sets = {"all": torch.ones(len(test), dtype=torch.bool),
            "blocked_target": torch.tensor([r.block > 0 for r in test]),
            "multi_hit": torch.tensor([r.targets[2] > 1 for r in test]),
            "repeat_play": torch.tensor([r.repeated for r in test]),
            "slippery_encounter": torch.tensor([r.encounter == "VANTOM_BOSS" for r in test])}
    scores = {}
    for name, features in x.items():
        pred = predict(features, y, len(train))
        scores[name] = {k: metrics(pred[m], y[len(train):][m]) for k, m in sets.items() if m.any()}
    if damage_head:
        with torch.no_grad():
            pred = model.effect_head(x["final"][len(train):].to(device)).cpu()
            pred[:, :3] *= torch.tensor(DAMAGE_SCALES)
            pred[:, 3] = pred[:, 3].sigmoid()
        scores["trained_head"] = {k: metrics(pred[m], y[len(train):][m]) for k, m in sets.items() if m.any()}
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(round=payload["updates"], checkpoint_sha256=digest, fit=len(train),
                holdout={k: int(m.sum()) for k, m in sets.items()}, scores=scores,
                lethal_count=int(y[len(train):, 3].sum()), protocol=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate(args.checkpoint, torch.device(args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Combat probe R{report['round']} {report['holdout']} {report['scores']['final']['all']}", flush=True)


if __name__ == "__main__":
    main()
