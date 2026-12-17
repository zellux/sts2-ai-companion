"""Paired pure-policy evaluation: It-11 vs It-12 with swaps off and on."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from .it11_macro_search import COMBAT


def play(job):
    from combat import Combat
    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
    from .it12_potions import PotionPolicy

    package, seeds = job
    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    base = Cycle5OnnxMacroPolicy(ROOT / "experiments/it11_macro_package")
    student = PotionPolicy(package)
    rows = []
    with Combat() as eng:
        for seed in seeds:
            wins = []
            swaps = opportunities = 0
            for mp, enabled in [(base, False), (student, False), (student, True)]:
                mp.reset_episode()
                st = eng.run_reset(seed, swap_potions=enabled)
                for _ in range(6000):
                    if st["phase"] in ("victory", "game_over", "stopped"):
                        break
                    if st["phase"] == "combat":
                        idx = cp.act(st["combat"])
                    else:
                        idx = mp.act(st)
                        opportunities += any(a["type"] == "swap_potion" for a in st["actions"])
                        swaps += st["actions"][idx]["type"] == "swap_potion"
                    st = eng.run_step(idx)
                else:
                    raise RuntimeError(f"Step limit: {seed}")
                wins.append(int(st["phase"] == "victory"))
            rows.append([*wins, swaps, opportunities])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    seeds = [f"S12DEV{i}" for i in range(args.n)]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.package, seeds[k::args.workers]) for k in range(min(args.n, args.workers))]
        base, off, on, swaps, opp = np.array([r for batch in pool.map(play, jobs) for r in batch]).T
    report = dict(n=args.n, prefix="S12DEV", package=str(args.package), it11=base.mean(),
                  it12_off=off.mean(), it12_on=on.mean(), swaps_per_run=swaps.mean(),
                  opportunities_per_run=opp.mean(), swap_effect=_paired_ci(on - off),
                  total_effect=_paired_ci(on - base), other_changes=_paired_ci(off - base))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
