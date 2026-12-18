"""Evaluate the original, fixed-pool and exploratory students on identical S12DEV seeds."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from .it11_macro_search import COMBAT


def play(job):
    from combat import Combat
    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from .it12_potions import PotionPolicy

    packages, seeds = job
    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    agents = [PotionPolicy(path) for path in packages]
    rows = []
    with Combat() as eng:
        for seed in seeds:
            group = []
            for mp in agents:
                mp.reset_episode()
                st = eng.run_reset(seed, swap_potions=True)
                counts = Counter()
                for _ in range(6000):
                    if st["phase"] in ("victory", "game_over", "stopped"):
                        break
                    if st["phase"] == "combat":
                        i = cp.act(st["combat"])
                    else:
                        i = mp.act(st)
                        a = st["actions"][i]
                        if st["act_index"] == 0 and a.get("purpose") == "remove":
                            kinds = {b["card"]["kind"] for b in st["actions"]
                                     if b.get("purpose") == "remove" and b.get("card")
                                     and not b["card"].get("upgraded")}
                            if {"StrikeIronclad", "DefendIronclad"} <= kinds:
                                counts["opportunities"] += 1
                                counts[a["card"]["kind"]] += 1
                    st = eng.run_step(i)
                else:
                    counts["timeouts"] += 1
                group.append((int(st["phase"] == "victory"), dict(counts)))
            rows.append((seed, group))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, default=ROOT / "experiments/it12_macro/r1/pkg")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixed", type=Path)
    group.add_argument("--soft", nargs=3, type=Path, metavar=("C", "D", "E"))
    group.add_argument("--kl", nargs=3, type=Path, metavar=("F", "G", "H"))
    ap.add_argument("--explore", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    if args.soft or args.kl:
        arms = ["kl_f", "kl_g", "kl_h"] if args.kl else ["soft_c", "soft_d", "soft_e"]
        names = ["original", "explore", *arms]
        packages = [args.original, args.explore, *(args.kl or args.soft)]
        pairs = [(arm, baseline) for arm in names[2:] for baseline in names[:2]]
    else:
        names = ["original", "fixed", "explore"]
        packages = [args.original, args.fixed, args.explore]
        pairs = [("fixed", "original"), ("explore", "fixed"), ("explore", "original")]
    seeds = [f"S12DEV{i}" for i in range(args.n)]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(packages, seeds[k:k + 50]) for k in range(0, len(seeds), 50)]
        rows = {}
        for batch in pool.map(play, jobs):
            rows.update(batch)
            if len(rows) % 500 == 0 or len(rows) == len(seeds):
                print(f"{len(rows)}/{len(seeds)} paired seeds", flush=True)
    report = dict(n=args.n, prefix="S12DEV", arms={}, differences={})
    wins = {}
    for i, name in enumerate(names):
        wins[name] = np.array([rows[s][i][0] for s in seeds])
        counts = Counter()
        for seed in seeds:
            counts.update(rows[seed][i][1])
        manifest = json.loads((packages[i] / "manifest.json").read_text())
        report["arms"][name] = dict(sha256=manifest["onnx_sha256"], victories=int(wins[name].sum()),
                                    rate=float(wins[name].mean()), timeouts=counts.pop("timeouts", 0),
                                    act1_removals=dict(counts))
    for a, b in pairs:
        delta = wins[a] - wins[b]
        report["differences"][f"{a}_minus_{b}"] = dict(
            **_paired_ci(delta), gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    report["timeout_seeds"] = [s for s in seeds if any(c.get("timeouts") for _, c in rows[s])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
