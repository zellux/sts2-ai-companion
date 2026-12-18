"""Evaluate sampled F5 policies on the archived It-11 leaf-scoring development maps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_weights
from .curriculum import MULTI_HEAD
from .model import RunTransformer
from .observation import RunEncoder
from .rollout_pool import ParallelCurriculumPool

SOURCE = Path("experiments/it11_search/leaf_scoring_r5_600.json")
OUT = Path("target/f5_compare")


def run(steps):
    data = json.loads(SOURCE.read_text())
    arms = data["episodes"]
    seeds = [r["seed"] for r in next(iter(arms.values()))]
    assert len(set(seeds)) == 600 and all([r["seed"] for r in rows] == seeds for rows in arms.values())
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    model = RunTransformer(RunEncoder(), num_value_heads=5, value_logits=True).to(device).eval()
    with ParallelCurriculumPool(5, 24, max_steps=5000) as pool:
        for step in steps:
            path = Path(f"target/terminal_10m_f5/tier-{step:03d}.pt")
            load_weights(path, model)
            torch.manual_seed(110800)
            rows = []
            for j in range(0, len(seeds), 200):
                batch = seeds[j : j + 200]
                games, _ = pool.collect(batch, dict.fromkeys(batch, MULTI_HEAD), model, device, greedy=False)
                for k, game in zip(batch, games, strict=True):
                    assert game.seed == k
                    s = game.end.state
                    rows.append(
                        dict(
                            seed=k,
                            floor=s["total_floor"],
                            victory=s["phase"] == "victory",
                            a1=s["act_index"] >= 1,
                            a2=s["act_index"] >= 2,
                            limit=game.end.truncation,
                        )
                    )
                del games
                print(
                    step,
                    len(rows),
                    sum(x["victory"] for x in rows),
                    np.mean([x["floor"] for x in rows]),
                    flush=True,
                )
            (OUT / f"{step}.json").write_text(
                json.dumps(dict(rows=rows, sha=hashlib.sha256(path.read_bytes()).hexdigest()))
            )


REPORT = Path("experiments/terminal_10m/it11_comparison.json")


def summarize(steps):
    arms = json.loads(SOURCE.read_text())["episodes"]
    pkg = "experiments/it11_macro/distill_v5_r5/pkg"
    variants = {"pure": "pure:" + pkg, "search": "search:" + pkg, "h8": "search:" + pkg + "#horizon=8"}
    seeds = [f"S11SC{i}" for i in range(600)]

    def scores(rows):
        if [r["seed"] for r in rows] != seeds or any(r.get("limit") for r in rows):
            raise ValueError("Expected complete S11SC0–599 in order")
        return np.array([[r["floor"], 100 * int(r["victory"])] for r in rows])

    base = {name: scores(arms[key]) for name, key in variants.items()}
    samples = np.random.default_rng(42).multinomial(600, np.full(600, 1 / 600), size=10000)

    def compare(delta):
        bounds = np.percentile(samples @ delta / 600, [2.5, 97.5], axis=0)
        return np.vstack([delta.mean(axis=0), bounds]).T.round(5).tolist()

    report = dict(
        source=str(SOURCE),
        seeds="S11SC0..599",
        baseline_arms=variants,
        sampling=dict(temperature=1, torch_seed=110800, batch_size=200, max_steps=5000),
        metrics=["ending_floor", "wins_percent"],
        interval="paired delta, low, high (95% percentile bootstrap, 10000 draws per contrast)",
        baseline={n: v.mean(axis=0).round(5).tolist() for n, v in base.items()},
        f5={},
    )
    for step in sorted(steps):
        data = json.loads((OUT / f"{step}.json").read_text())
        x = scores(data["rows"])
        report["f5"][step] = dict(
            sha256=data["sha"],
            means=x.mean(axis=0).round(5).tolist(),
            paired={n: compare(x - v) for n, v in base.items()},
            reached_act3=sum(r["victory"] or r["a2"] for r in data["rows"]),
            floors=x[:, 0].tolist(),
            win_indices=np.flatnonzero(x[:, 1]).tolist(),
        )
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=int, nargs="+")
    parser.add_argument("--report", action="store_true", help="Summarize already collected checkpoints")
    args = parser.parse_args()
    (summarize if args.report else run)(args.steps)
