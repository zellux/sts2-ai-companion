"""Iteration 10: is the Act 3 Boss wall the deck or the combat play? Clairvoyant search ceiling.

Fair search (determinized worlds, It-09 heavy B6 K24 D48) reached only ~25% on Act 3 Bosses, which we read
as "the decks are too weak". But that search shares the policy prior and critic it is trying to improve.
Here the same real Act 3 Boss starts (same seeds) are played with search branches that keep the TRUE hidden
state (draw order, enemy RNG; `perfect=True`), i.e. a cheating player that knows the future:

  pure          - It-09 policy, no search
  fair_heavy    - B6 K24 D48, always search (It-09 heavy ceiling)
  perfect       - B6 K1 D48, true future
  perfect_full  - every legal action (no prior filter, no prior bonus), true future, rollouts to the end (D400)

If even perfect_full wins only ~30%, the decks really cannot beat the Act 3 Bosses with this policy family
and the fix is deck building (macro). If it wins far more, the decks are winnable and combat play is the
wall. Diagnostic only: perfect search is never used for play or advice.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_oracle_ceiling --out experiments/it10_diag/oracle_ceiling_act3.json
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

COMBAT = ROOT / "experiments" / "it09_combat_package"
ACT3 = ("TEST_SUBJECT_BOSS", "QUEEN_BOSS", "AEONGLASS_BOSS")
ACT2 = ("KAISER_CRAB_BOSS", "THE_INSATIABLE_BOSS", "KNOWLEDGE_DEMON_BOSS")
ARMS = {  # top_b, worlds, depth, perfect
    "pure": None,
    "fair_heavy": (6, 24, 48, False),
    "perfect": (6, 1, 48, True),
    "perfect_full": (99, 1, 400, True),
}


def _worker(args):
    chunk, arm = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    spec = ARMS[arm]
    out = []
    with Combat() as eng:
        if spec is None:
            pol = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
        else:
            b, k, d, perfect = spec
            cfg = SearchConfig(top_b=b, worlds=k, rollout_depth=d, budget_ms=math.inf, conf_thresh=1.01,
                               prior_weight=0.0 if b >= 99 else 0.02, hp_penalty_coef=0.0, perfect=perfect,
                               min_prior=-1.0 if b >= 99 else 1e-4)
            pol = InfosetSearchPolicy(eng, package_dir=COMBAT, config=cfg, conserve_potions=True)
        for ci, c in chunk:
            seed = _case_seed(c, ci)
            if spec is not None:
                pol.reset_episode(seed)
                pol.set_act(2 if c["encounter"] in ACT3 else 1)
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                           max_energy=c.get("max_energy", 3), deck=c["deck"], relics=c["relics"], potions=c["potions"])
            rounds = 0
            for _ in range(600):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                rounds = max(rounds, int(st.get("round", 0)))
                st = eng.step(pol.act(st))
            boss_hp = sum(int(e.get("hp", 0)) for e in st.get("enemies", []))
            out.append((ci, st["status"] == "won", rounds, boss_hp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sample", type=int, default=500)
    ap.add_argument("--bosses", default="act3", help="act3 | act2")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = ROOT / "experiments" / "it09_data"
    bosses = ACT3 if args.bosses == "act3" else ACT2
    dev = [c for c in json.loads((data / "harvest_dev.json").read_text()) if c["encounter"] in bosses]
    tr = [c for c in json.loads((data / "harvest_train.json").read_text()) if c["encounter"] in bosses]
    cases = dev + random.Random(0).sample(tr, min(args.train_sample, len(tr)))
    enc = np.array([c["encounter"] for c in cases])
    idx = list(enumerate(cases))
    random.Random(1).shuffle(idx)  # balance slow fights across workers
    wins, rep = {}, {"n": len(cases), "arms": {}}
    for arm in args.arms.split(","):
        t0 = time.time()
        jobs = [(idx[w::args.workers * 3], arm) for w in range(args.workers * 3)]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = sorted(r for part in ex.map(_worker, jobs) for r in part)
        w = np.array([r[1] for r in rows], float)
        wins[arm] = w
        row = {"spec": ARMS[arm], "win": float(w.mean()), "secs": round(time.time() - t0, 1),
               "per_boss": {b: float(w[enc == b].mean()) for b in bosses},
               "lost_rounds": float(np.mean([r[2] for r in rows if not r[1]] or [0])),
               "lost_boss_hp_left": float(np.mean([r[3] for r in rows if not r[1]] or [0]))}
        if arm != "pure":
            row["vs_pure"] = _paired_ci(w - wins["pure"])
        rep["arms"][arm] = row
        print(f"{arm:13s} win={w.mean()*100:5.1f}% " + " ".join(f"{b[:5]}={v*100:.1f}" for b, v in row["per_boss"].items())
              + f" lost: rounds={row['lost_rounds']:.1f} boss_hp_left={row['lost_boss_hp_left']:.0f} t={row['secs']}s", flush=True)
        args.out.write_text(json.dumps(rep, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
