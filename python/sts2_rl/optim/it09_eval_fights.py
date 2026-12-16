"""Iteration 9: paired fight-level evaluation of combat packages on fixed real fight starts.

Every package plays every case with the same combat seed, pure and/or with the reproducible search
teacher (Elite/Boss style, hp_penalty 0 for Boss rooms is not needed here: same TEACHER config as the
targets). Reports win rate by act/room and paired 95% CIs vs the first package.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_eval_fights \
      --cases experiments/it09_data/harvest_dev.json --pkgs experiments/stage7g_combat_package experiments/it09_combat/pkg_seed_0 \
      --arms pure search --out experiments/it09_combat/eval_dev.json
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from .it09_search_targets import TEACHER, _case_seed


def _worker(args):
    chunk, pkg, arm = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    out = []
    with Combat() as eng:
        pol = (InfosetSearchPolicy(eng, package_dir=Path(pkg), config=TEACHER, conserve_potions=True) if arm == "search"
               else Stage2OnnxCombatPolicy(package_dir=Path(pkg), conserve_potions=True))
        for ci, c in chunk:
            seed = _case_seed(c, ci)
            if arm == "search":
                pol.reset_episode(seed)
                pol.set_act(("OVERGROWTH", "HIVE", "GLORY").index(c["act"]))
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                           max_energy=c.get("max_energy", 3), deck=c["deck"], relics=c["relics"], potions=c["potions"])
            for _ in range(400):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                st = eng.step(pol.act(st))
            won = st["status"] == "won"
            hp = int(st.get("player", {}).get("hp", 0)) if won else 0
            out.append((ci, won, hp / max(1, c["max_hp"])))
    return out


def run(cases, pkg, arm, workers):
    idx = list(enumerate(cases))
    jobs = [(idx[w::workers], str(pkg), arm) for w in range(workers) if idx[w::workers]]
    with ProcessPoolExecutor(workers) as ex:
        res = sorted(r for part in ex.map(_worker, jobs) for r in part)
    return np.array([r[1] for r in res], float), np.array([r[2] for r in res], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--key", default=None, help="key inside a dict-of-lists case file (e.g. normal)")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--pkgs", nargs="+", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["pure", "search"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cases = json.loads(args.cases.read_text())
    if args.key:
        cases = cases[args.key]
    if args.sample and len(cases) > args.sample:
        cases = random.Random(0).sample(cases, args.sample)
    groups = sorted({f"{c['act']}/{c['room']}" for c in cases})
    gidx = {g: np.array([f"{c['act']}/{c['room']}" == g for c in cases]) for g in groups}
    report = {"cases": str(args.cases), "key": args.key, "n": len(cases), "rows": {}}
    for arm in args.arms:
        base = None
        for pkg in args.pkgs:
            w, hp = run(cases, pkg, arm, args.workers)
            name = f"{arm} | {pkg.relative_to(ROOT) if pkg.is_absolute() else pkg}"
            row = {"win": float(w.mean()), "groups": {g: [int(w[m].sum()), int(m.sum())] for g, m in gidx.items()}}
            if base is None:
                base = w
            else:
                row["vs_first"] = _paired_ci(w - base)
                row["groups_vs_first"] = {g: _paired_ci(w[m] - base[m]) for g, m in gidx.items()}
            report["rows"][name] = row
            gs = " ".join(f"{g.split('/')[0][:4]}/{g.split('/')[1][:4]}={v[0]/max(1,v[1])*100:.1f}%" for g, v in row["groups"].items())
            ci = row.get("vs_first")
            print(f"[{name}] win={row['win']*100:.1f}% {gs}" + (f" | d={ci['mean']*100:+.1f}% [{ci['ci95_low']*100:+.1f},{ci['ci95_high']*100:+.1f}]" if ci else ""), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
