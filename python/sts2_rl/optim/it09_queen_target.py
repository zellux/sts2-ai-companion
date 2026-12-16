"""Iteration 9: causal target test on real Queen starts (Queen vs her Torch Head Amalgam minion).

Same starts, same seeds, same card choices; only the target of targeted cards/potions is overridden:
  model   - Combat v5 as is
  queen   - always aim at the Queen when she is alive
  amalgam - always aim at the Torch Head Amalgam while it is alive
Optionally with the reproducible search teacher (the override applies to the action search returns).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_queen_target --out experiments/it09_diag/queen_target.json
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

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
KINDS = {"queen": "Queen", "amalgam": "Torch Head Amalgam"}


def _retarget(st, idx, rule):
    if rule == "model":
        return idx
    acts = st["actions"]
    a = acts[idx]
    if a.get("target") is None or a.get("type") not in ("play", "potion"):
        return idx
    want = next((int(e["id"]) for e in st["enemies"] if e["kind"] == KINDS[rule] and int(e["hp"]) > 0), None)
    if want is None:
        return idx
    key = "slot"
    for j, b in enumerate(acts):
        if b.get("type") == a.get("type") and b.get(key) == a.get(key) and b.get("target") == want:
            return j
    return idx


def _worker(args):
    chunk, rule, arm = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    out = []
    with Combat() as eng:
        pol = (InfosetSearchPolicy(eng, package_dir=COMBAT, config=TEACHER, conserve_potions=True) if arm == "search"
               else Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True))
        for ci, c in chunk:
            seed = _case_seed(c, ci)
            if arm == "search":
                pol.reset_episode(seed)
                pol.set_act(2)
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"], max_energy=c.get("max_energy", 3),
                           deck=c["deck"], relics=c["relics"], potions=c["potions"])
            r = 0
            for _ in range(500):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                r = int(st.get("round", r))
                st = eng.step(_retarget(st, pol.act(st), rule))
            out.append((ci, st["status"] == "won", r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="pure", choices=["pure", "search"])
    ap.add_argument("--train-sample", type=int, default=600)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = [c for c in json.loads((ROOT / "experiments/it09_data/harvest_dev.json").read_text()) if c["encounter"] == "QUEEN_BOSS"]
    tr = [c for c in json.loads((ROOT / "experiments/it09_data/harvest_train.json").read_text()) if c["encounter"] == "QUEEN_BOSS"]
    random.Random(0).shuffle(tr)
    cases = dev + tr[: args.train_sample]
    idx = list(enumerate(cases))
    res = {}
    for rule in ("model", "queen", "amalgam"):
        jobs = [(idx[w::args.workers], rule, args.arm) for w in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = sorted(r for part in ex.map(_worker, jobs) for r in part)
        res[rule] = (np.array([r[1] for r in rows], float), np.array([r[2] for r in rows], float))
    rep = {"arm": args.arm, "n": len(cases)}
    for rule, (w, rd) in res.items():
        rep[rule] = {"win": float(w.mean()), "rounds": float(rd.mean())}
        if rule != "model":
            rep[rule]["vs_model"] = _paired_ci(w - res["model"][0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
