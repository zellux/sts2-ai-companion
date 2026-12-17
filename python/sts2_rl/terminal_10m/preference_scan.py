"""Screen every directed F5 reward pair on paired three-card offers."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from combat import Combat
from .observation import TokenBatch
from .preference_pair import CACHE, ROOT, RunEncoder, collate, inputs, load, sha256

OUT = CACHE.parent
EGGS = {"MoltenEgg": "Attack", "ToxicEgg": "Skill", "FrozenEgg": "Power"}


def catalog():
    with Combat() as e:
        pool, relics = inputs(e)
    cards = [dict(c, upgraded=0, upgradable=True) for c in pool if c["rarity"] in ("Common","Uncommon","Rare")]
    assert len(cards) == 80 and len(relics) == 122
    return cards, relics


def add(s, c):
    if c is None:
        return s
    field = "deck" if "card_type" in c else "relics"
    return dict(s, **{field: s[field]+[c]})


def offer(triple, egg):
    actions = []
    for i, c in enumerate(triple):
        if c["card_type"] == egg:
            c = dict(c, upgraded=1, upgradable=False)
        actions.append(dict(type="pick_card", reward_index=0, card_index=i, card=c))
    return actions + [dict(type="skip_reward", reward_index=0, reward_kind="card")]


def expand(t, idx):
    return TokenBatch(t.features[idx], tuple(v[idx] for v in t.ids), t.mask[idx])


def batches(s, grid, cards, sources, encoder, device, validate):
    # A three-card offer is independent of the added item except for duplicate
    # counts (exclude those cells), and reward upgrades (encode all three slots).
    states = [add(s, item) for item in sources]
    first = offer([cards[i] for i in grid[0]], None)
    base = collate([encoder.encode(dict(t, actions=first)) for t in states], device)
    types = [None, *EGGS.values()]
    actions = [offer([cards[i] for i in ids], egg) for egg in types for ids in grid]
    templates = collate([encoder.encode(dict(s, actions=a)) for a in actions], device)["action"]
    kinds = [types.index(EGGS.get(item["kind"])) if item else 0 for item in sources]
    indices = np.asarray(kinds)[:, None] * len(grid) + np.arange(len(grid))
    def gather(ix, rows):
        t = expand(templates, rows)
        # Skip has a length-dependent penalty for a large deck (protocol_7d).
        t.features[:, 3] = base["action"].features[ix, 3]
        return t

    if validate:
        # Compare expanded inputs, including every intervention and all egg cases,
        # against the regular encoder on a legal offer for each item.
        pairs = [(i, next((j for j in range(len(grid)) if i-1 not in grid[j]), None)) for i in range(len(states))]
        # A real competitor can be present throughout. It is masked in every such test.
        pairs = [(i, j) for i, j in pairs if j is not None]
        src = [i for i, _ in pairs]
        direct = collate([encoder.encode(dict(states[i], actions=actions[indices[i,j]])) for i,j in pairs], device)
        for key, t in direct.items():
            ref = expand(base[key], src) if key != "action" else gather(src, [indices[i,j] for i,j in pairs])
            for a, b in zip((t.features, t.mask, *t.ids), (ref.features, ref.mask, *ref.ids), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    for start in range(0, len(states), 48):
        end = min(len(states), start+48)
        ix = torch.arange(start, end, device=device).repeat_interleave(len(grid))
        batch = {k: expand(t, ix) for k, t in base.items() if k != "action"}
        batch["action"] = gather(ix, torch.as_tensor(indices[start:end].flatten(), device=device))
        yield batch


def collect_fresh():
    from contextlib import ExitStack
    from .env import FullRunEnv, legal_actions
    from ..optim.it12_boss_search import predict
    device = torch.device("cuda")
    enc = RunEncoder()
    model = load((OUT/"tier-678.pt").resolve(), enc, device)
    rewards = {}
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(128)]
        for offset in (0, 128):
            active = {}
            for i, e in enumerate(engines):
                key = f"F5SWEEP{offset+i}"
                active[key] = FullRunEnv(e)
                active[key].reset(key)
            while active:
                states = {k: e.current.state for k, e in active.items()}
                keys = [k for k, s in states.items() if len(legal_actions(s)) > 1]
                probs = predict([states[k] for k in keys], model, enc, device)
                choices = {k: p.index(max(p)) for k, p in zip(keys, probs, strict=True)}
                for k, s in states.items():
                    if (s["phase"] == "rewards" and s["total_floor"] >= 5 and
                            sum(a["type"] == "pick_card" for a in s["actions"]) == 3):
                        rewards[k] = s
                        del active[k]
                    elif s["act_index"] > 0 or active[k].step(choices.get(k, 0)).done:
                        del active[k]
    (OUT/"fresh_rewards.json").write_text(json.dumps(rewards))
    return rewards


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", nargs="+", type=int, default=[678,640])
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = json.loads(CACHE.read_text())
    assert data["checkpoint"] == sha256(ROOT/"tier-580.pt")
    if args.fresh:
        data["rewards"] = collect_fresh()
    cards, relics = catalog()
    sources = [None, *cards, *relics]
    enc = RunEncoder()
    device = torch.device("cuda")
    for step in args.rounds:
        name = f"tier-{step}.pt"
        weights = OUT/name if (OUT/name).exists() else ROOT/name
        model = load(weights.resolve(), enc, device)
        rng = np.random.default_rng(51000+step)
        results, masks, grids, seeds = [], [], [], []
        start = monotonic()
        for seed, s in data["rewards"].items():
            owned = {i["kind"] for i in s["deck"]+s["relics"]}
            if owned.intersection(EGGS):
                continue
            perm = rng.permutation(len(cards))
            grid = np.append(perm, perm[0]).reshape(-1,3)
            if args.fresh:
                # Every focal card competes against two original reward identities.
                # Base levels are standardized, except for the three egg relics.
                names = [item["kind"] for item in cards]
                original = [a["card"]["kind"] for a in s["actions"] if a["type"] == "pick_card"]
                if not set(original) <= set(names):
                    continue
                perm = np.arange(len(cards))
                choices = [names.index(k) for k in original]
                grid = np.array([[i, *[c for c in choices if c != i][:2]] for i in perm])
            parts = [model(batch)[0].logits for batch in batches(
                s, grid, cards, sources, enc, device, len(results) % 64 == 0)]
            raw = torch.cat(parts).cpu().numpy().reshape(len(sources), -1, 4)
            # Align target order. The repeated final slot is competition only.
            if args.fresh:
                picks, skip = raw[:, :, 0], raw[:, :, 3]
                win = raw.argmax(2) == 0
                same_offer = grid
            else:
                picks = raw[:, :, :3].reshape(len(sources), -1)[:, :len(cards)][:, perm.argsort()]
                skip = np.repeat(raw[:, :, 3], 3, axis=1)[:, :len(cards)][:, perm.argsort()]
                win = raw.argmax(2)[:, :, None] == np.arange(3)
                win = win.reshape(len(sources), -1)[:, :len(cards)][:, perm.argsort()]
                same_offer = grid[perm.argsort()//3]
            ids = np.arange(len(sources)-1)
            mask = (np.array([item["kind"] not in owned for item in sources[1:]])[:,None]
                    & np.array([item["kind"] not in owned for item in cards])[None,:]
                    & ~(ids[:,None,None] == same_offer[None,:,:]).any(2))
            results.append(np.stack([np.exp(picks), picks-skip, win], axis=-1))
            masks.append(mask)
            seeds.append(seed)
            grids.append(same_offer)
            if len(seeds) % 32 == 0:
                print(step, len(seeds), round(monotonic()-start, 1), flush=True)
        tag = "fresh" if args.fresh else "scan"
        np.savez(OUT/f"{tag}-{step}.npz", scores=results, valid=masks, seeds=seeds,
                 grid=grids, names=[i["kind"] for i in sources[1:]], digest=sha256(weights))
        print("finished", step, len(seeds), round(monotonic()-start,1), flush=True)


if __name__ == "__main__":
    main()
