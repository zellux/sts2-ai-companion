"""Branch at first natural offers. Keep future policy fixed, resample alternatives."""

import argparse
import json
import random
from contextlib import ExitStack
from pathlib import Path

import torch
from combat import Combat
from . import checkpoint
from .behavior_collect import ROOT
from .env import legal_actions
from .model import RunTransformer
from .observation import RunEncoder, collate


def menu(s, item):
    if s["phase"] == "ancient":
        cand = {i for i, a in enumerate(s["actions"]) if a.get("relic_id") == item}
        other = {
            i for i, a in enumerate(s["actions"]) if a["type"] == "ancient_option"
        } - cand
    elif s["phase"] == "rewards":
        cards = s["actions"]
        cand = {
            i
            for i, a in enumerate(cards)
            if a["type"] == "pick_card" and a["card"]["id"] == item
        }
        if not cand:
            return
        rid = cards[min(cand)]["reward_index"]
        other = {
            i
            for i, a in enumerate(cards)
            if a.get("reward_index") == rid
            and a["type"] in ("skip_reward", "pick_card")
        } - cand
    else:
        return
    if cand and other:
        return min(cand), sorted(other)


def restore(e, key, prefix, item):
    s = e.run_reset(key)
    for j in prefix:
        if menu(s, item):
            e.run_save()
            assert e.run_load() == s
            return s
        s = e.run_step(j)
    raise ValueError(key)


def scores(states, model, enc):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(collate([enc.encode(s) for s in states], torch.device("cuda")))[
            0
        ].probs.tolist()


@torch.inference_mode()
def branch(rows, item, model, enc, rep):
    engines, keys, roots = zip(*rows)
    probs = scores(roots, model, enc)
    results = []
    for take in (False, True):
        active = {}
        rng = [random.Random(f"{k}/{rep}") for k in keys]
        out = [[0, 0] for _ in keys]
        for i, (e, key, root, p) in enumerate(
            zip(engines, keys, roots, probs, strict=True)
        ):
            e.run_load()
            cand, opts = menu(root, item)
            weights = [p[j] for j in opts]
            other = random.Random(f"alt/{key}/{rep}").choices(
                opts, weights=weights if sum(weights) else None
            )[0]
            active[i] = e.run_step(cand if take else other)
        for step in range(2500):
            if not active:
                break
            ids = list(active)
            for i, p in zip(ids, scores(active.values(), model, enc), strict=True):
                s = active[i]
                if (
                    s["phase"] == "combat"
                    and s["act_index"] == 2
                    and s["combat"]["room"] == "Boss"
                ):
                    out[i][0] = 1
                n = len(legal_actions(s))
                j = rng[i].choices(range(n), weights=p[:n])[0]
                s = engines[i].run_step(j)
                if s["phase"] in ("victory", "game_over"):
                    out[i][1] = int(s["phase"] == "victory")
                    del active[i]
                else:
                    active[i] = s
        assert not active
        results.append(out)
    return list(zip(*results, strict=True))


@torch.inference_mode()
def pick_shift(batch, model, enc, item):
    roots = [s for _, _, s in batch]
    rates = []
    for version in (960, 980):
        checkpoint.load_weights(
            Path(f"target/terminal_10m_f5/tier-{version}.pt"), model
        )
        preds = scores(roots, model, enc)
        rates.append([])
        for s, p in zip(roots, preds, strict=True):
            cand, others = menu(s, item)
            group = s["actions"][cand]["reward_index"]
            picks = [
                j
                for j, a in enumerate(s["actions"])
                if a.get("reward_index") == group
                and a.get("card", {}).get("id") == item
            ]
            mass = sum(p[j] for j in picks)
            rates[-1].append(mass / (mass + sum(p[j] for j in others)))
    return {k: [a, b] for (_, k, _), a, b in zip(batch, *rates, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", type=Path)
    args = parser.parse_args()
    root = args.confirm or ROOT
    torch.set_num_threads(1)
    enc = RunEncoder()
    model = RunTransformer(enc, num_value_heads=5, value_logits=True).eval().cuda()
    cases = {(1220, "HELLRAISER"): {}, (980, "STAMPEDE"): {}, (980, "PAELS_FLESH"): {}}
    if args.confirm:
        cases = {(980, "STAMPEDE"): {}}
    for path in root.glob("*.jsonl"):
        with path.open() as inp:
            for line in inp:
                if not line.endswith("\n"):
                    continue
                (s, k), _, _, log = json.loads(line)
                for (r, item), items in cases.items():
                    if s == f"R{r}" and any(
                        z[0] in ("ancient", "rewards")
                        and menu(dict(phase=z[0], actions=z[-2]), item)
                        for z in log
                    ):
                        items[k] = log[0][1]
    with ExitStack() as stack, (root / "branches.txt").open("w") as out:
        engines = [
            stack.enter_context(Combat()) for _ in range(max(map(len, cases.values())))
        ]
        for (r, item), items in cases.items():
            checkpoint.load_weights(Path(f"target/terminal_10m_f5/tier-{r}.pt"), model)
            batch = [
                (e, k, restore(e, k, items[k], item))
                for e, k in zip(engines, sorted(items))
            ]
            assert len(batch) == len(items)
            if args.confirm:
                (root / "shift.json").write_text(
                    json.dumps(pick_shift(batch, model, enc, item))
                )
            for rep in range(2):
                res = branch(batch, item, model, enc, rep)
                for (_, k, _), v in zip(batch, res, strict=True):
                    print(json.dumps([r, item, k, rep, v]), file=out)
                out.flush()
                print(item, len(res), rep, flush=True)


if __name__ == "__main__":
    main()
