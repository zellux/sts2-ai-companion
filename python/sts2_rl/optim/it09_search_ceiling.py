"""Iteration 9: how much better can combat get? Pure policy vs current search vs heavier search.

Same dev fight starts, same combat seeds; only the search strength changes. The heaviest search that
still improves tells us how far the pure policy is from what the current model + lookahead can reach
(a lower bound on the combat ceiling; root-only search cannot exceed one step of policy improvement).

Arms (name: top_b, worlds, rollout_depth, conf_thresh):
  pure      - no search
  cur       - 3, 6, 18, 0.90  (It-08 / It-09 teacher)
  always    - 3, 6, 18, 1.01  (search every decision)
  wide      - 6, 6, 18, 1.01
  worlds    - 3, 24, 18, 1.01
  deep      - 3, 6, 48, 1.01
  heavy     - 6, 24, 48, 1.01

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_search_ceiling --sample 700 --out experiments/it09_diag/search_ceiling.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage7_opt.infoset_search import SearchConfig
from .it09_search_targets import _case_seed

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
ARMS = {
    "pure": None,
    "cur": (3, 6, 18, 0.90),
    "always": (3, 6, 18, 1.01),
    "wide": (6, 6, 18, 1.01),
    "worlds": (3, 24, 18, 1.01),
    "deep": (3, 6, 48, 1.01),
    "heavy": (6, 24, 48, 1.01),
}
ACTS = ("OVERGROWTH", "HIVE", "GLORY")


def _cfg(spec):
    b, k, d, conf = spec
    return SearchConfig(top_b=b, worlds=k, rollout_depth=d, budget_ms=math.inf, conf_thresh=conf,
                        prior_weight=0.02, hp_penalty_coef=0.0)


def _worker(args):
    chunk, pkg, arm = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    out = []
    with Combat() as eng:
        spec = ARMS[arm]
        pol = (Stage2OnnxCombatPolicy(package_dir=Path(pkg), conserve_potions=True) if spec is None
               else InfosetSearchPolicy(eng, package_dir=Path(pkg), config=_cfg(spec), conserve_potions=True))
        for ci, c in chunk:
            seed = _case_seed(c, ci)
            if spec is not None:
                pol.reset_episode(seed)
                pol.set_act(ACTS.index(c["act"]))
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                           max_energy=c.get("max_energy", 3), deck=c["deck"], relics=c["relics"], potions=c["potions"])
            for _ in range(400):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                st = eng.step(pol.act(st))
            out.append((ci, st["status"] == "won"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "experiments/it09_data/harvest_dev.json")
    ap.add_argument("--pkg", type=Path, default=COMBAT)
    ap.add_argument("--sample", type=int, default=700)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cases = json.loads(args.cases.read_text())
    if args.sample and len(cases) > args.sample:
        cases = random.Random(0).sample(cases, args.sample)
    groups = sorted({f"{c['act']}/{c['room']}" for c in cases})
    gmask = {g: np.array([f"{c['act']}/{c['room']}" == g for c in cases]) for g in groups}
    idx = list(enumerate(cases))
    wins, rep = {}, {"pkg": str(args.pkg), "n": len(cases), "arms": {}}
    # the largest chunks first would balance better, but round-robin over shuffled cases is close enough
    for arm in args.arms.split(","):
        t0 = time.time()
        jobs = [(idx[w::args.workers], str(args.pkg), arm) for w in range(args.workers) if idx[w::args.workers]]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = sorted(r for part in ex.map(_worker, jobs) for r in part)
        w = np.array([r[1] for r in rows], float)
        wins[arm] = w
        row = {"spec": ARMS[arm], "win": float(w.mean()), "secs": round(time.time() - t0, 1),
               "groups": {g: float(w[m].mean()) for g, m in gmask.items()}}
        if arm != "pure" and "pure" in wins:
            row["vs_pure"] = _paired_ci(w - wins["pure"])
        if arm not in ("pure", "cur") and "cur" in wins:
            row["vs_cur"] = _paired_ci(w - wins["cur"])
        rep["arms"][arm] = row
        gs = " ".join(f"{g.split('/')[0][:4]}/{g.split('/')[1][:4]}={v*100:.1f}" for g, v in row["groups"].items())
        ci = row.get("vs_cur")
        print(f"{arm:7s} win={w.mean()*100:.1f}% {gs} t={row['secs']}s"
              + (f" | vs cur {ci['mean']*100:+.1f} [{ci['ci95_low']*100:+.1f},{ci['ci95_high']*100:+.1f}]" if ci else ""), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
