"""Specificity of conditional picks on a common offer panel, with matched deck swaps."""
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from .mechanism_probe import permutations
from .preference_pair import CACHE, ROOT, RunEncoder, collate, inputs, load, sha256


def old_rank():
    folder = CACHE.parent
    a = json.loads((folder / "contexts.json").read_text())
    cards = [a["cards"][i] for i in a["pickable"]]
    with np.load(folder / "mechanics-580.npz") as saved:
        assert str(saved["digest"]) == a["checkpoint"]
        m = saved["scores"].mean(0)
    names = [c["kind"] for c in cards]
    i, j = names.index("Cinder"), names.index("EvilEye")
    p = permutations(cards)[1:]
    grid = m - m[p[:, i], p[:, j]].mean()
    def indices(k):
        return [n for n, c in enumerate(cards) if all(c[f] == cards[k][f] for f in
                ("card_type", "cost", "is_x_cost"))]
    pool = grid[np.ix_(indices(i), indices(j))]
    return dict(value=grid[i, j], rank_from_low=int((pool < grid[i, j]).sum())+1, total=pool.size,
                median=np.median(pool), row_mean=grid[i, indices(j)].mean(), pool_mean=pool.mean(), column_mean=grid[indices(i), j].mean(),
                within_stratum_residual=grid[i, j]-grid[i, indices(j)].mean()-grid[indices(i), j].mean()+pool.mean())


def panel(data, cards, sources, targets):
    exclude = set(sources + targets)
    cases = []
    for seed, s in data["rewards"].items():
        owned = {x["kind"] for x in s["deck"] + s["relics"]}
        if owned & (exclude | {"MoltenEgg", "ToxicEgg", "FrozenEgg"}):
            continue
        options = [a["card"] for a in s["actions"] if a["type"] == "pick_card"
                   and a["card"]["kind"] not in exclude]
        if len(options) < 2:
            continue
        pos = int(seed) % 3
        row = []
        for t in targets:
            offer = options[:2]
            offer.insert(pos, cards[t])
            actions = [dict(type="pick_card", card=c, card_index=j, reward_index=0)
                       for j, c in enumerate(offer)]
            actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
            for source in [None, *sources]:
                deck = s["deck"] + ([cards[source]] if source else [])
                row.append((dict(s, actions=actions, deck=deck), pos))
        cases.append(row)
    return cases


@torch.inference_mode()
def scores(cases, model, enc, device, targets, sources):
    batch = [trial for row in cases for trial in row]
    values = []
    for start in range(0, len(batch), 256):
        block = batch[start:start+256]
        logits = model(collate([enc.encode(s) for s, _ in block], device))[0].logits.cpu().numpy()
        pos = np.array([i for _, i in block])
        pick = logits[np.arange(len(block)), pos]
        values.append(np.stack([pick-logits[:, 3], np.exp(pick)*100, (logits.argmax(1)==pos)*100], axis=1))
    return np.concatenate(values).astype(float).reshape(len(cases), len(targets), len(sources)+1, 3)


def summarize(x, sources, targets, focal):
    n = len(x)
    idx = np.random.default_rng(580).integers(n, size=(5000, n))
    def stats(v):
        lo, hi = np.quantile(v[idx].mean(1), [.025, .975], axis=0)
        return dict(mean=v.mean(0).round(6).tolist(), low=lo.round(6).tolist(), high=hi.round(6).tolist())
    add = x[:, :, 1:] - x[:, :, :1]
    swap = x[:, :, 1] - x[:, :, 2:].mean(2)
    out = dict(n=n, sources=sources, targets=targets, add_means=add.mean(0).round(6).tolist(),
               baseline=x[:, :, 0].mean(0).round(6).tolist(),
               changes={t: dict(add=stats(add[:, i, 0]), swap=stats(swap[:, i]),
                                promoted=int((add[:, i, 0, 2] > 0).sum()),
                                demoted=int((add[:, i, 0, 2] < 0).sum())) for i, t in enumerate(targets)})
    def gap(v):
        return v[:, :focal].mean(1)-v[:, focal:].mean(1)
    out["specificity"] = dict(add=stats(gap(add[:, :, 0])), swap=stats(gap(swap)))
    if len(sources) > 2:
        # Center each control on the mean of all controls, including itself.
        others = add[:, :, 1:]
        out["control_gaps"] = gap(others-others.mean(2, keepdims=True)).mean(0).round(6).tolist()
    return out


PANELS = {
    "exhaust": ("Cinder PerfectedStrike FightMe TearAsunder Unrelenting Uppercut",
                "EvilEye Armaments ShrugItOff Colossus Taunt", 1),
    "strength": ("Inflame StoneArmor", "TwinStrike Thrash SwordBoomerang Conflagration IronWave Headbutt Thunderclap PommelStrike", 4),
    "offering": ("Offering BattleTrance", "Rupture StoneArmor", 1),
    "rupture": ("Rupture StoneArmor", "Offering BattleTrance", 1),
}


def main():
    data = json.loads(CACHE.read_text())
    assert data["checkpoint"] == sha256(ROOT/"tier-580.pt")
    with Combat() as e:
        cards = {c["kind"]: dict(c, upgraded=0, upgradable=True) for c in inputs(e)[0]}
    enc, device = RunEncoder(), torch.device("cuda")
    torch.set_num_threads(2)
    result = dict(metrics=["log_odds_vs_skip", "pick_probability_pp", "top_choice_pp"], old=old_rank())
    for name in ("tier-640.pt", "tier-580.pt", "initial.pt"):
        model = load(name, enc, device)
        tests = {}
        for label, (a, b, focal) in PANELS.items():
            sources, targets = a.split(), b.split()
            cases = panel(data, cards, sources, targets)
            x = scores(cases, model, enc, device, targets, sources)
            tests[label] = summarize(x, sources, targets, focal)
            print(name, label, len(cases), tests[label]["specificity"]["swap"], flush=True)
        result[name] = dict(checkpoint=sha256(ROOT/name), tests=tests)
    Path("experiments/terminal_10m/f5_preference_controls.json").write_text(
        json.dumps(result, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
