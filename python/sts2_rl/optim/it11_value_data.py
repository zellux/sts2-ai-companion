"""Iteration 11: data for a run-value function V(run state) -> P(victory), E[final floor].

Plays fresh runs with the frozen It-09 combat + It-10 macro (pure, deterministic) and records the macro
encoder observation at every map screen (one per floor), labelled with the run's final outcome. These
are the leaves macro search will evaluate: "how good is this run from here, under the current policies".

Each worker writes one .npz shard (state_vec float16, relic_ids/potion_ids int16, per-sample run index,
act, floor, HP ratio) plus per-run outcomes; shards are resumable.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_value_data --n 20000 --out experiments/it11_data/value_v1
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "it09_combat_package"
MACRO = ROOT / "experiments" / "it10_macro_package"


def _work(args):
    path, seeds, combat, macro = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    cp = Stage2OnnxCombatPolicy(package_dir=Path(combat), conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(Path(macro))
    enc = mp.encoder
    sv, rel, pot, run_idx, act, floor, hp = [], [], [], [], [], [], []
    runs = []
    with Combat() as eng:
        for ri, s in enumerate(seeds):
            st = eng.run_reset(s)
            mp.reset_episode()
            for _ in range(5000):
                ph = st["phase"]
                if ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    c = st["combat"]
                    if not c.get("actions"):
                        break
                    st = eng.run_step(cp.act(c))
                    continue
                acts = st.get("actions") or []
                if not acts:
                    break
                if ph == "map":
                    o = enc.encode(st)
                    sv.append(o["state_vec"].astype(np.float16))
                    rel.append(o["relic_ids"].astype(np.int16))
                    pot.append(o["potion_ids"].astype(np.int16))
                    run_idx.append(ri)
                    act.append(int(st.get("act_index", 0)))
                    floor.append(int(st.get("total_floor", 0)))
                    hp.append(float(st.get("hp", 0)) / max(1, int(st.get("max_hp", 1))))
                st = eng.run_step(mp.act(st))
            won = st.get("phase") == "victory"
            runs.append({"seed": s, "victory": won, "floor": int(st.get("total_floor", 0)),
                         "act": 3 if won else int(st.get("act_index", 0))})
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, state_vec=np.stack(sv), relic_ids=np.stack(rel), potion_ids=np.stack(pot),
                        run_idx=np.array(run_idx, np.int32), act=np.array(act, np.int8),
                        floor=np.array(floor, np.int16), hp=np.array(hp, np.float16),
                        victory=np.array([r["victory"] for r in runs], bool),
                        final_floor=np.array([r["floor"] for r in runs], np.int16),
                        final_act=np.array([r["act"] for r in runs], np.int8),
                        seeds=np.array([r["seed"] for r in runs]))
    tmp.rename(path)
    return path.name, len(runs), len(sv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--prefix", default="S11V")
    ap.add_argument("--runs-per-shard", type=int, default=250)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--combat", type=Path, default=COMBAT)
    ap.add_argument("--macro", type=Path, default=MACRO)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta.json").write_text(json.dumps({"n": args.n, "prefix": args.prefix, "combat": str(args.combat),
                                                    "macro": str(args.macro)}, indent=1) + "\n")
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    shards = [seeds[i: i + args.runs_per_shard] for i in range(0, len(seeds), args.runs_per_shard)]
    jobs = [(args.out / f"shard_{k:04d}.npz", sh, str(args.combat), str(args.macro)) for k, sh in enumerate(shards)
            if not (args.out / f"shard_{k:04d}.npz").exists()]
    print(f"runs={args.n} shards={len(shards)} todo={len(jobs)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(_work, j) for j in jobs]), 1):
            name, nr, ns = f.result()
            el = time.time() - t0
            print(f"{name} runs={nr} samples={ns} {n}/{len(jobs)} {el:.0f}s eta={el / n * (len(jobs) - n):.0f}s", flush=True)


if __name__ == "__main__":
    main()
