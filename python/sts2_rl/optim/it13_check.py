"""Unit checks and independent matched-budget verification for It-13."""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from .it13_explore import Root, allocate, alternatives, group_key


def check_sampler():
    def card(index, kind="StrikeIronclad", upgraded=0):
        return dict(type="select_card", purpose="remove", index=index,
                    card=dict(kind=kind, upgraded=upgraded))

    acts = [card(0), card(1), card(2, upgraded=1), card(3, "DefendIronclad"),
            dict(type="cancel_select")]
    mask = np.array([False, False, False, False, True])
    p = np.array([.5, .5, 0., 0., 0.])
    first = set()
    for seed in range(100):
        draw = alternatives(dict(actions=acts), p, 0, mask, random.Random(seed))
        assert set(draw) == {2, 3}
        first.add(draw[0])
    assert first == {2, 3}
    assert group_key(0, card(0)) != group_key(1, card(1, upgraded=1))
    assert group_key(0, dict(type="choose_node")) != group_key(1, dict(type="choose_node"))

    for seed in range(100):
        rng = random.Random(seed)
        roots = [Root(str(i), p, 0, [0, 1, 2], [0, 2, 3][:rng.randint(2, 3)], i, True)
                 for i in range(12)]
        roots += [Root("audit", p, 0, [], [0, 3], None, False) for _ in range(seed % 8)]
        roots.append(Root("potion", p, 0, [0, 1, 2], [0, 1, 2], 12, False))
        allocate(roots, rng)
        assert sum(len(r.new) for r in roots) == 39
        assert roots[-1].new == [0, 1, 2]
        for r in roots:
            assert (not r.new and r.row is None) or (len(r.new) >= 2 and r.new[0] == r.ref)
            assert len(set(r.new)) == len(r.new)


def verify(source, out):
    cfg = json.loads((source / "config.json").read_text())
    other = json.loads((out / "config.json").read_text())
    assert other.pop("exploration") and other == cfg
    total = 0
    for k in range(min(cfg["shards"], cfg["n"])):
        budget = []
        for path in (source, out):
            with np.load(path / f"shard_{k}.npz") as data:
                cand, run = data["cand"], data["run"]
                for name in ("pol", "choice"):
                    assert (cand == data[name][:, None]).any(1).all()
                assert np.isfinite(data["q"][cand >= 0]).all()
                assert data["action_mask"][np.where(cand >= 0)[0], cand[cand >= 0]].all()
                budget.append(np.bincount(run, weights=(cand >= 0).sum(1)))
        np.testing.assert_array_equal(*budget)
        total += int(budget[0].sum()) * cfg["worlds"]
    assert total == json.loads((out / "coverage.json").read_text())["rollouts"]
    print(f"Matched {total} candidate-world rollouts per arm over {cfg['n']} runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_sampler()
    verify(args.source, args.out)
