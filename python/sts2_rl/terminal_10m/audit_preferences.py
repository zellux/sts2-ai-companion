"""Paired synthetic checks of atlas scores, without simulating combat outcomes."""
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

RELIC_TESTS = {
    "CharonsAshes": ["Cinder", "BurningPact", "TrueGrit", "FiendFire", "Stoke"],
    "StrikeDummy": ["Anger", "TwinStrike", "PommelStrike"],
    "FrozenEgg": ["Rage", "Inflame"],
}


def summary(x):
    return dict(mean=round(float(np.mean(x)), 5), positive=int((x > 0).sum()),
                negative=int((x < 0).sum()))


@torch.inference_mode()
def audit(engine, model, enc, archive):
    catalog, relics = inputs(engine)
    assert catalog == archive["cards"] and relics == archive["relics"]
    cards = {catalog[i]["kind"]: dict(catalog[i], upgraded=0, upgradable=True)
             for i in archive["pickable"]}
    rs = {r["kind"]: r for r in relics}
    assert cards.keys() <= enc.combat.protocol.card_to_idx.keys()
    assert rs.keys() <= enc.combat.protocol.relic_to_idx.keys()
    tests = [("Cinder", "EvilEye"), ("EvilEye", "Cinder")]
    tests.extend((r, c) for r, names in RELIC_TESTS.items() for c in names)
    rng = np.random.default_rng(48301)
    results = []
    for source, target in tests:
        def matched(name):
            def group(c):
                return c["cost"], c["card_type"], c["is_x_cost"]
            return [k for k in cards if k != name and group(cards[k]) == group(cards[name])]
        controls = matched(source) if source in cards else []
        targets = [target, *matched(target)] if controls else [target]
        pool = sorted(set(cards) - {source} - set(controls) - set(targets))
        samples = []
        for k in range(64):
            state = engine.run_reset(f"F5AUDIT{k}")
            floor = int(rng.integers(5, 15))
            chosen = rng.choice(pool, 2 + floor // 3, replace=False)
            state.update(phase="rewards", hp=int(rng.integers(28, 78)), act_floor=floor,
                         total_floor=floor, deck=state["deck"] + [cards[c] for c in chosen[2:]])
            obs = []
            for t in targets:
                actions = [dict(type="pick_card", reward_index=0, card_index=j, card=cards[c])
                           for j, c in enumerate([t, *chosen[:2]])]
                actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
                for name in [None, source, *controls]:
                    obs.append(enc.encode(dict(state, actions=actions,
                                               deck=state["deck"] + ([cards[name]] if name in cards else []),
                                               relics=state["relics"] + ([rs[name]] if name in rs else []))))
                if source == "FrozenEgg":
                    # Normal card rewards upgrade every eligible Power, including competitors.
                    for action in actions[:-1]:
                        if action["card"]["card_type"] == "Power":
                            action["card"] = dict(action["card"], upgraded=1, upgradable=False)
                    obs.append(enc.encode(dict(state, actions=actions, relics=state["relics"] + [rs[source]])))
            policy = model(collate(obs, torch.device("cpu")))[0]
            logits = policy.logits.numpy()
            samples.append(np.stack([logits[:, 0] - logits[:, 3], policy.probs.numpy()[:, 0],
                                     logits.argmax(1) == 0], axis=-1).reshape(len(targets), -1, 3))
        x = np.array(samples, dtype=float)
        result = dict(source=source, target=target, controls=controls, comparison_targets=targets[1:])
        for label, ref in [("absent", x[:, :, 0]), ("matched", x[:, :, 2:].mean(2) if controls else None)]:
            if ref is None:
                continue
            diff = x[:, :, 1] - ref
            result[label] = dict(log_odds=summary(diff[:, 0, 0]), probability=summary(diff[:, 0, 1]),
                                 greedy=summary(diff[:, 0, 2]))
            if controls:
                result[label]["specificity"] = summary(diff[:, 0, 0] - diff[:, 1:, 0].mean(1))
        if source == "FrozenEgg":
            diff = x[:, 0, 2] - x[:, 0, 0]
            result["with_upgrades"] = dict(log_odds=summary(diff[:, 0]), probability=summary(diff[:, 1]),
                                           greedy=summary(diff[:, 2]))
        if source in rs:
            values = np.array(archive["effects"])[:, list(cards).index(target), list(rs).index(source)]
            result["atlas"] = summary(values)
        results.append(result)
        print(source, target, result["absent"], result.get("matched", result.get("atlas")), flush=True)
    return results, replay(engine, model, enc, cards)


def replay(engine, model, enc, cards):
    """Recreate the eight original offers, isolating the effect of centering."""
    from .mechanism_probe import permutations
    rng = np.random.default_rng(127)
    pool = list(cards.values())
    names = list(cards)
    i, j = names.index("Cinder"), names.index("EvilEye")
    sources = [n for n, c in enumerate(pool) if c["cost"] == 2 and c["card_type"] == "Attack" and n != i]
    perm = permutations(pool)[1:]
    cached = np.load("target/f5_atlas/mechanics-580.npz")["scores"]
    rows = []
    for k, centered in enumerate(cached):
        state = engine.run_reset(f"F5MECH{k}")
        floor = (4, 7, 10, 13)[k % 4]
        extra = rng.choice(len(pool), 1 + k % 4, replace=False)
        order = rng.permutation(len(pool))
        start = list(order).index(j) // 3 * 3
        offer = list(order[start:start + 3])
        offer += list(order[:3 - len(offer)])
        actions = [dict(type="pick_card", reward_index=0, card_index=n, card=pool[t])
                   for n, t in enumerate(offer)]
        actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
        state.update(phase="rewards", hp=(71, 40, 61, 35, 43, 74, 32, 65)[k], actions=actions,
                     total_floor=floor, act_floor=floor)
        base = state["deck"] + [pool[t] for t in extra]
        obs = [enc.encode(dict(state, deck=base + [pool[n]])) for n in [i, *sources]]
        logits = model(collate(obs, torch.device("cpu")))[0].logits.numpy()
        odds = logits[:, offer.index(j)] - logits[:, 3]
        rows.append([odds[0] - odds[1:].mean(), centered[i, j] - centered[sources, j].mean(),
                     centered[i, j] - centered[perm[:, i], perm[:, j]].mean()])
    return {label: summary(x) for label, x in zip(
        ("fixed_offer", "after_centering", "atlas"), np.array(rows).T, strict=True)}


if __name__ == "__main__":
    torch.set_num_threads(2)
    weights = Path("target/terminal_10m_f5/tier-580.pt")
    archive = json.loads(Path("target/f5_atlas/contexts.json").read_text())
    assert sha256(weights) == archive["checkpoint"]
    enc = RunEncoder()
    model = RunTransformer(enc).eval()
    checkpoint.load_weights(weights, model)
    with Combat() as engine:
        results, original = audit(engine, model, enc, archive)
    Path("experiments/terminal_10m/f5_preference_audit.json").write_text(
        json.dumps(dict(checkpoint=archive["checkpoint"], contexts_per_pair=64, original_eight=original, results=results),
                   indent=2, allow_nan=False) + "\n")
