"""Export F5 embedding geometry and a controlled reward-choice probe as standalone HTML."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from . import checkpoint
from .atlas_refs import mobile_cards, with_refs
from .evaluate_boss import sha256
from .model import RunTransformer
from .observation import RunEncoder, collate


@torch.inference_mode()
def probe(cards, relics, engine, model, enc):
    # Rotate candidate sets across contexts. Every relic sees the same offers in each.
    rng = np.random.default_rng(580)
    contexts = [
        (5, 65, ["Anger", "ShrugItOff"]),
        (8, 46, ["Inflame", "TwinStrike", "PommelStrike"]),
        (10, 59, ["TrueGrit", "BurningPact", "FeelNoPain", "BodySlam"]),
        (13, 34, ["Uppercut", "Bloodletting", "BattleTrance", "Impervious"]),
    ]
    lookup = {c["kind"]: dict(c, upgraded=0, upgradable=True) for c in cards}
    pickable = [i for i, c in enumerate(cards) if c["rarity"] in ("Common", "Uncommon", "Rare")]
    effects = []
    hidden = []
    captured = {}
    def capture(module, inputs, output):
        captured["tokens"] = output
    handle = model.norm.register_forward_hook(capture)
    for index, (floor, hp, extra) in enumerate(contexts):
        state = engine.run_reset(f"F5PROBE{index}")
        state.update(phase="rewards", hp=hp, total_floor=floor, act_floor=floor,
                     deck=state["deck"] + [lookup[k] for k in extra])
        order = rng.permutation(pickable)
        matrix = np.zeros((len(cards), len(relics)))
        card_vectors = np.zeros((len(cards), model.policy_head.in_features))
        relic_vectors = []
        for start in range(0, len(order), 3):
            ids = order[start:start + 3]
            offer = list(ids) + list(order[:3 - len(ids)])
            actions = [dict(type="pick_card", reward_index=0, card_index=j,
                            card=lookup[cards[i]["kind"]]) for j, i in enumerate(offer)]
            actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
            observations = [enc.encode(dict(state, actions=actions, relics=state["relics"] + [r]))
                            for r in relics]
            batch = collate(observations, torch.device("cpu"))
            if batch["relic"].mask.shape[1] != 2 or batch["potion"].mask.shape[1] != 0:
                raise ValueError("unexpected token layout for synthetic reward")
            logits = model(batch)[0].logits.numpy()
            # Sequence tail: starter relic, replacement relic, three offers, skip.
            tokens = captured.pop("tokens").numpy()
            card_vectors[ids] = tokens[:, -4:-1].mean(0)[:len(ids)]
            relic_vectors.append(tokens[:, -5])
            matrix[ids] = (logits[:, :len(ids)] - logits[:, 3:4]).T
        hidden.append((card_vectors[pickable], np.mean(relic_vectors, axis=0)))
        a = matrix[pickable]
        # Remove main effects: card popularity and general willingness to take a card.
        effects.append(a - a.mean(0) - a.mean(1, keepdims=True) + a.mean())
        print("finished context", index, flush=True)
    handle.remove()
    latent = {}
    for i, kind in enumerate(("card", "relic")):
        labels = ([cards[j]["card_type"] for j in pickable] if not i else [r["rarity"] for r in relics])
        latent[kind] = geometry(np.mean([h[i] for h in hidden], axis=0), labels)
    return dict(latent=latent, contexts=contexts, pickable=pickable, effects=np.round(effects, 5).tolist())


def inputs(engine):
    catalog = engine.list_catalog()
    return (sorted(catalog["ironclad_cards"], key=lambda c: c["kind"]),
            sorted([r for r in catalog["relics"] if r["rarity"] in
                    ("Common", "Uncommon", "Rare", "Shop")], key=lambda r: r["kind"]))


def run_probe(weights, out):
    torch.set_num_threads(3)
    enc = RunEncoder()
    model = RunTransformer(enc)
    checkpoint.load_weights(weights, model)
    model.eval()
    with Combat() as engine:
        cards, relics = inputs(engine)
        data = probe(cards, relics, engine, model, enc)
    out.write_text(json.dumps(dict(checkpoint=sha256(weights), cards=cards, relics=relics, **data)))


def geometry(x, labels):
    # Center and L2-normalize before both cosine ranking and PCA.
    x = x.astype(float) - x.mean(0, dtype=float)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    near = np.argsort(-sim)[:, :5]
    y = np.asarray(labels)
    agree = (y[near] == y[:, None]).mean()
    null = (np.equal.outer(y, y).sum() - len(y)) / (len(y) * (len(y) - 1))
    rng = np.random.default_rng(42)
    perms = np.array([rng.permutation(y) for _ in range(1999)])
    score = (perms[:, near] == perms[:, :, None]).mean((1, 2))
    p = (1 + np.count_nonzero(score >= agree)) / 2000
    z = x - x.mean(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    coords = u[:, :2] * s[:2]
    return dict(xy=coords.round(5).tolist(), nn=near.tolist(),
                cosine=np.take_along_axis(sim, near, axis=1).round(4).tolist(),
                share=round(float(agree), 5), chance=round(float(null), 5), p=p,
                variance=round(float((s[:2] ** 2).sum() / (s ** 2).sum()), 5))


def analyze(root, data):
    enc = RunEncoder()
    effects = np.array(data["effects"])
    results = {}
    for kind in ("card", "relic"):
        items = ([data["cards"][i] for i in data["pickable"]] if kind == "card" else data["relics"])
        labels = [t["card_type" if kind == "card" else "rarity"] for t in items]
        ids = [getattr(enc.combat.protocol, kind + "_to_idx")[i["kind"]] for i in items]
        assert min(ids) >= 2 and len(set(ids)) == len(items)
        group = "hand" if kind == "card" else "relic"
        views = {}
        for step in (0, 20, 100, 300, 580):
            path = root / ("initial.pt" if not step else f"tier-{step:03d}.pt")
            if step == 580 and sha256(path) != data["checkpoint"]:
                raise ValueError("probe checkpoint mismatch")
            w = torch.load(path, map_location="cpu", weights_only=True)["model"]
            raw = w[f"embeddings.{kind}.weight"].numpy()[ids]
            if not step:
                initial = raw.copy()
            proj = w[f"projections.{group}.weight"].numpy()[:, -64:]
            matrices = dict(raw=raw, projected=raw @ proj.T)
            if step:
                matrices["delta"] = raw - initial
            for key, x in matrices.items():
                views[f"{key}-{step}"] = geometry(x, labels)
        profile = effects.mean(0)
        if kind == "relic":
            profile = profile.T
        views["profile-580"] = geometry(profile, labels)
        views["latent-580"] = data["latent"][kind]
        results[kind] = views
    return results


def export(root, cache, out):
    from scipy.cluster.hierarchy import linkage, leaves_list
    data = json.loads(cache.read_text())
    data["views"] = analyze(root, data)
    data["cards"] = [data["cards"][i] for i in data.pop("pickable")]
    del data["latent"]
    a = np.array(data["effects"]).mean(0)
    data["orders"] = [leaves_list(linkage(m, method="average", metric="cosine",
                                         optimal_ordering=True)).tolist() for m in (a, a.T)]
    template = Path(__file__).with_name("representation.html").read_text()
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(with_refs(template, out, data["checkpoint"]).replace("/*PROBE_DATA*/", json.dumps(data, separators=(",", ":"))))
    mobile_cards(out, data, a)
    report = {"checkpoint": data["checkpoint"], "contexts": data["contexts"]}
    for kind, views in data["views"].items():
        report[kind] = {key: {k: v[k] for k in ("share", "chance", "p", "variance")}
                        for key, v in views.items()}
    report["examples"] = []
    for sign in (1, -1):
        for idx in np.argsort(-sign * a.ravel()):
            i, j = np.unravel_index(idx, a.shape)
            scores = np.array(data["effects"])[:, i, j]
            if (sign * scores > 0).all():
                report["examples"].append(dict(card=data["cards"][i]["kind"], relic=data["relics"][j]["kind"],
                                               scores=scores.tolist(), mean=round(float(scores.mean()), 4)))
                if len(report["examples"]) % 6 == 0:
                    break
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("target/terminal_10m_f5"))
    parser.add_argument("--out", type=Path, default=Path("target/f5_atlas"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "contexts.json"
    if not args.reuse:
        run_probe(args.root / "tier-580.pt", cache)
    export(args.root, cache, args.out)
