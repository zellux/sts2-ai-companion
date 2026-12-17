"""Fresh fixed-offer checks for six selected exploratory pairs."""
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from . import checkpoint
from .evaluate_boss import sha256
from .model import RunTransformer
from .observation import RunEncoder, collate
from .representation_probe import inputs

PAIRS = [
    ("Inflame", "TwinStrike"), ("Inflame", "Conflagration"), ("Offering", "Rupture"),
    ("BurningPact", "DarkEmbrace"), ("FiendFire", "FeelNoPain"), ("Impervious", "BodySlam"),
]


@torch.inference_mode()
def check(model, engine, cards, encoder):
    rng = np.random.default_rng(9217)
    output = []
    for source, target in PAIRS:
        def match(name):
            c = cards[name]
            return c["card_type"], c["cost"], c["is_x_cost"]
        sources = [source] + [n for n in cards if n != source and match(n) == match(source)]
        targets = [target] + [n for n in cards if n != target and match(n) == match(target)]
        available = sorted(set(cards) - set(sources) - set(targets))
        shifts, contrasts = [], []
        for k in range(32):
            state = engine.run_reset(f"F5VERIFY{k}")
            floor = int(rng.integers(5, 15))
            chosen = rng.choice(available, 2 + floor // 3, replace=False)
            state.update(phase="rewards", hp=int(rng.integers(28, 78)), act_floor=floor, total_floor=floor)
            base = state["deck"] + [cards[n] for n in chosen[2:]]
            obs = []
            for t in targets:
                offer = [t, *chosen[:2]]
                actions = [dict(type="pick_card", reward_index=0, card_index=j, card=cards[n])
                           for j, n in enumerate(offer)]
                actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
                for s in sources:
                    obs.append(encoder.encode(dict(state, deck=base + [cards[s]], actions=actions)))
            logits = model(collate(obs, torch.device("cpu")))[0].logits.numpy()
            odds = (logits[:, 0] - logits[:, 3]).reshape(len(targets), len(sources))
            diff = odds[:, 0] - odds[:, 1:].mean(1)
            shifts.append(float(diff[0]))
            contrasts.append(float(diff[0] - diff[1:].mean()))
        def stats(x):
            return dict(mean=round(float(np.mean(x)), 4), positive=sum(v > 0 for v in x),
                        values=np.round(x, 5).tolist())
        output.append(dict(source=source, target=target, alternatives=sources[1:],
                           comparison_cards=targets[1:], fixed_offer=stats(shifts),
                           specificity=stats(contrasts)))
    return output


if __name__ == "__main__":
    torch.set_num_threads(3)
    encoder = RunEncoder()
    model = RunTransformer(encoder).eval()
    results = {}
    with Combat() as engine:
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True) for c in inputs(engine)[0]
                 if c["rarity"] in ("Common", "Uncommon", "Rare")}
        for name in ("initial.pt", "tier-580.pt"):
            path = Path("target/terminal_10m_f5") / name
            checkpoint.load_weights(path, model)
            results[name] = dict(digest=sha256(path), pairs=check(model, engine, cards, encoder))
    out = Path("target/f5_atlas")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
