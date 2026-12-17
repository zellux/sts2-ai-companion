"""Test mechanic proximity and directional deck responses with type/cost-matched controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from . import checkpoint
from .atlas_refs import with_refs
from .evaluate_boss import sha256
from .model import RunTransformer
from .observation import RunEncoder, collate
from .representation_probe import inputs

# Direct enablers and payoff candidates, selected from sts2-core card and power rules.
# Membership may overlap. Exhaust here means exhausting another card, not self-exhaust.
GROUPS = {
    "Exhaust": ("Brand BurningPact Cinder FiendFire Havoc SecondWind Stoke Thrash TrueGrit",
                "AshenStrike DarkEmbrace DrumOfBattle EvilEye FeelNoPain HowlFromBeyond PactsEnd"),
    "Strength": ("Brand DemonForm Dominate FightMe Inflame Rupture SetupStrike",
                 "Conflagration Dismantle ExpectAFight FiendFire Spite SwordBoomerang TearAsunder Thrash TwinStrike Whirlwind"),
    "Block": ("Armaments BloodWall Colossus CrimsonMantle EvilEye ExpectAFight FeelNoPain FlameBarrier Impervious IronWave Rage SecondWind ShrugItOff StoneArmor Taunt TrueGrit",
              "Barricade BodySlam Juggernaut Unmovable"),
    "HP loss": ("BloodWall Bloodletting Brand Breakthrough CrimsonMantle Hemokinesis Inferno Offering",
                "Rupture Spite TearAsunder"),
    "Energy": ("Bloodletting DrumOfBattle ForgottenRitual Offering Pyre",
               "Barricade Bludgeon Cascade DemonForm ExpectAFight HowlFromBeyond Mangle Stomp Whirlwind"),
}
RELICS = ["CharonsAshes", "Brimstone", "ParryingShield", "SelfFormingClay", "IceCream"]


@torch.inference_mode()
def measure(weights, engine, cards):
    enc = RunEncoder()
    model = RunTransformer(enc)
    checkpoint.load_weights(weights, model)
    model.eval()
    n = len(cards)
    cards = [dict(c, upgraded=0, upgradable=True) for c in cards]
    indices = [enc.combat.protocol.card_to_idx[c["kind"]] for c in cards]
    ids = model.embeddings["card"].weight[indices].numpy()
    rng = np.random.default_rng(127)
    all_scores, hidden = [], []
    captures = []
    handle = model.norm.register_forward_hook(lambda m, args, out: captures.append(out.numpy()))
    for k in range(8):
        state = engine.run_reset(f"F5MECH{k}")
        floor = (4, 7, 10, 13)[k % 4]
        state.update(phase="rewards", hp=(71, 40, 61, 35, 43, 74, 32, 65)[k],
                     total_floor=floor, act_floor=floor)
        extra = rng.choice(n, 1 + k % 4, replace=False)
        deck = state["deck"] + [cards[i] for i in extra]
        order = rng.permutation(n)
        scores = np.zeros((n, n))
        vectors = np.zeros((n, 320))
        for start in range(0, n, 3):
            targets = order[start:start + 3]
            offer = list(targets) + list(order[:3 - len(targets)])
            actions = [dict(type="pick_card", reward_index=0, card_index=j, card=cards[i])
                       for j, i in enumerate(offer)]
            actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
            obs = [enc.encode(dict(state, deck=deck + [c], actions=actions)) for c in cards]
            logits = model(collate(obs, torch.device("cpu")))[0].logits.numpy()
            scores[:, targets] = logits[:, :len(targets)] - logits[:, 3:4]
            vectors[targets] = captures.pop()[:, -4:-1].mean(0)[:len(targets)]
        # Exclude duplicates and remove broad effects on willingness to take any card.
        np.fill_diagonal(scores, np.nan)
        scores -= np.nanmean(scores, axis=1, keepdims=True)
        scores -= np.nanmean(scores, axis=0, keepdims=True)
        np.fill_diagonal(scores, 0)
        all_scores.append(scores)
        hidden.append(vectors)
        print(weights.name, k + 1, flush=True)
    handle.remove()
    return ids, np.mean(hidden, axis=0), np.array(all_scores)


def permutations(cards, size=9999):
    rng = np.random.default_rng(591)
    strata = {}
    for i, c in enumerate(cards):
        strata.setdefault((c["card_type"], "X" if c["is_x_cost"] else c["cost"]), []).append(i)
    perm = np.tile(np.arange(len(cards)), (size + 1, 1))
    for members in strata.values():
        perm[1:, members] = rng.permuted(perm[1:, members], axis=1)
    return perm


def cosine(x):
    x = x.astype(float) - x.mean(0, dtype=float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def summarize(values):
    return dict(observed=float(values[0]), expected=float(values[1:].mean()),
                excess=float(values[0] - values[1:].mean()),
                p=float(np.mean(values >= values[0])))


def evaluate(cards, archive, stages):
    names = [c["kind"] for c in cards]
    relic_names = [r["kind"] for r in archive["relics"]]
    assert [archive["cards"][i]["kind"] for i in archive["pickable"]] == names
    perm = permutations(cards)
    effects = np.array(archive["effects"])
    result = {}
    for (title, pair), relic in zip(GROUPS.items(), RELICS, strict=True):
        a, b = [[names.index(i) for i in side.split()] for side in pair]
        assert len(set(a + b)) == len(a + b)
        members = a + b
        left, right = np.triu_indices(len(members), 1)
        p = perm[:, members]
        def proximity(mat):
            return summarize(mat[p[:, left], p[:, right]].mean(1))
        source, target = perm[:, a, None], perm[:, None, b]
        def contrast(scores):
            values = scores.mean(0)[source, target]
            pairs = values[0] - values[1:].mean(0)
            return summarize(values.mean((1, 2))), pairs
        stats = {}
        for step, (ids, latent, scores, residual) in stages.items():
            response, grid = contrast(scores)
            stats[step] = dict(raw=proximity(cosine(ids)), latent=proximity(cosine(latent)),
                               residual=proximity(cosine(residual)), response=response, grid=grid.round(4).tolist())
        stats["profile"] = proximity(cosine(effects.mean(0)))
        relevant = b if title in ("Strength", "Energy") else a
        rel = effects[:, :, relic_names.index(relic)]
        stats["relic"] = dict(name=relic, **summarize(rel.mean(0)[perm[:, relevant]].mean(1)),
                              scores={names[i]: round(float(rel[:, i].mean()), 4) for i in relevant})
        stats["sources"], stats["targets"] = pair[0].split(), pair[1].split()
        pieces = [contrast(m[None]) for m in stages["580"][2]]
        stats["contexts"] = [round(summary["excess"], 5) for summary, _ in pieces]
        stats["cells"] = [grid.round(4).tolist() for _, grid in pieces]
        result[title] = stats
    return result


def residualize(latent, weight):
    x = latent - latent.mean(0)
    preference = x @ weight
    return x - np.outer(preference, preference @ x) / (preference @ preference), preference


def coordinates(x):
    norm = x - x.mean(0)
    norm /= np.linalg.norm(norm, axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(norm - norm.mean(0), full_matrices=False)
    xy = u[:, :2] * s[:2]
    return dict(xy=xy.round(6).tolist(), variance=float((s[:2] ** 2).sum() / (s ** 2).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("target/terminal_10m_f5"))
    parser.add_argument("--out", type=Path, default=Path("target/f5_atlas"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    archive = json.loads((args.out / "contexts.json").read_text())
    stages, snapshots = {}, {}
    with Combat() as engine:
        cards = [c for c in inputs(engine)[0] if c["rarity"] in ("Common", "Uncommon", "Rare")]
        for step, name in (("0", "initial.pt"), ("580", "tier-580.pt")):
            path = args.root / name
            cache = args.out / f"mechanics-{step}.npz"
            digest = sha256(path)
            if step == "580" and archive["checkpoint"] != digest:
                raise ValueError("relic probe checkpoint mismatch")
            if not args.reuse:
                x, h, scores = measure(path, engine, cards)
                np.savez(cache, ids=x, latent=h, scores=scores, digest=digest)
            with np.load(cache) as saved:
                if str(saved["digest"]) != digest:
                    raise ValueError("cache checkpoint mismatch")
                x, h, scores = saved["ids"], saved["latent"], saved["scores"]
            weight = torch.load(path, map_location="cpu", weights_only=True)["model"]["policy_head.weight"]
            residual, preference = residualize(h, weight.numpy()[0])
            stages[step] = (x, h, scores, residual)
            snapshots[step] = dict(digest=digest, latent=coordinates(h), residual=coordinates(residual),
                                   preference=preference.round(3).tolist())
    groups = evaluate(cards, archive, stages)
    checks = json.loads((args.out / "pairs.json").read_text())
    for stage, name in (("0", "initial.pt"), ("580", "tier-580.pt")):
        if checks[name]["digest"] != snapshots[stage]["digest"]:
            raise ValueError("pair check checkpoint mismatch")
        snapshots[stage]["pairs"] = checks[name]["pairs"]
    data = dict(cards=cards, stages=snapshots, groups=groups)
    gameplay = Path(__file__).resolve().parents[3] / "experiments/terminal_10m/f5_gameplay.json"
    preferences = gameplay.with_name("f5_preference_pair.json")
    if preferences.exists():
        paired = json.loads(preferences.read_text())
        if paired["tier-580.pt"]["checkpoint"] == archive["checkpoint"]:
            data["preferences"] = {key: paired[name]["tests"] for key, name in
                                   (("0", "initial.pt"), ("580", "tier-580.pt"), ("640", "tier-640.pt"))}
    controls = gameplay.with_name("f5_preference_controls.json")
    if controls.exists() and "preferences" in data:
        audit = json.loads(controls.read_text())
        if all(audit[name]["checkpoint"] == paired[name]["checkpoint"] for name in paired):
            data["controls"] = {key: audit[name]["tests"] for key, name in
                                (("0", "initial.pt"), ("580", "tier-580.pt"), ("640", "tier-640.pt"))}
            data["old_rank"] = audit["old"]
    if gameplay.exists():
        report = json.loads(gameplay.read_text())
        if report["checkpoint"] == archive["checkpoint"] and report["mode"] == "replace":
            data["gameplay"] = {k: report[k] for k in ("blocks", "wins", "floor", "arms", "benchmarks")}
            combat = gameplay.with_name("f5_combat_pair.json")
            if combat.exists():
                checks = json.loads(combat.read_text())
                if checks["checkpoint"] == report["checkpoint"]:
                    data["gameplay"]["combat"] = checks
    html = Path(__file__).with_name("mechanisms.html").read_text()
    (args.out / "mechanisms.html").write_text(with_refs(html, args.out, archive["checkpoint"]).replace("/*MECHANISMS*/", json.dumps(data, allow_nan=False)))
    for stats in groups.values():
        del stats["cells"]
        for step in stages:
            del stats[step]["grid"]
    summary = dict(checkpoints={s: v["digest"] for s, v in snapshots.items()}, groups=groups)
    (args.out / "mechanisms.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
