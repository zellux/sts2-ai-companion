"""Iteration 11: play whole runs with the macro rollout search and log every searched decision.

Each record holds the macro observation, the searched candidates, their mean leaf score and standard
error over the shared worlds, the policy's pick and the search's pick. Used to distill the search into
the macro policy (it11_distill.py). Shards: <out>/shard_<k>.npz (+ runs_<k>.json).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_search_data --n 3000 --out experiments/it11_data/search_v1
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from ..stage4.protocol import MACRO_OBS_KEYS
from .it11_macro_search import COMBAT, MACRO, VALUE, MacroSearch, MacroSearchConfig, RunValue

PHASES = ["rewards", "shop", "ancient", "card_select", "map", "event", "rest_site", "treasure", "bundles"]


def _worker(args, search_cls=MacroSearch):
    k, seeds, cfg, out, macro = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    policy = getattr(search_cls, "policy_cls", Cycle5OnnxMacroPolicy)
    mp = policy(Path(macro))
    runs, recs, run_of = [], [], []
    with Combat() as eng:
        ms = search_cls(eng, cp, mp, policy(Path(macro)), RunValue(Path(cfg["value"]) if cfg.get("value") else VALUE),
                         MacroSearchConfig(**cfg))
        for ri, s in enumerate(seeds):
            ms.records = []
            st = eng.run_reset(s, swap_potions=ms.swap_potions)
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
                if not st.get("actions"):
                    break
                st = eng.run_step(ms.act(st, s))
            won = st.get("phase") == "victory"
            run = {"seed": s, "victory": won, "floor": int(st.get("total_floor", 0)),
                   "act": int(st.get("act_index", 0)), "n_dec": len(ms.records)}
            if getattr(ms, "track_timeouts", False):
                run["timeout"] = st["phase"] not in ("victory", "game_over", "stopped")
            runs.append(run)
            recs += ms.records
            run_of += [ri] * len(ms.records)
    B = ms.record_encoder.max_actions if ms.swap_potions else 4
    return write_shard(out, k, runs, recs, run_of, B)


def write_shard(out, k, runs, recs, run_of, B):
    arr = {key: np.stack([r["obs"][key] for r in recs]) for key in MACRO_OBS_KEYS}
    arr["state_vec"] = arr["state_vec"].astype(np.float16)
    arr["action_feats"] = arr["action_feats"].astype(np.float16)
    cand = np.full((len(recs), B), -1, np.int16)
    q = np.full((len(recs), B), np.nan, np.float32)
    se = np.full((len(recs), B), np.nan, np.float32)
    pr = np.full((len(recs), B), np.nan, np.float32)
    for i, r in enumerate(recs):
        n = len(r["cands"])
        cand[i, :n], q[i, :n], se[i, :n], pr[i, :n] = r["cands"], r["q"], r["se"], r["probs"]
    tmp = out / f".partial_{k}.npz"
    np.savez_compressed(tmp, **arr, cand=cand, q=q, se=se, probs=pr,
                        pol=np.array([r["pol"] for r in recs], np.int16),
                        choice=np.array([r["choice"] for r in recs], np.int16),
                        phase=np.array([PHASES.index(r["phase"]) if r["phase"] in PHASES else -1 for r in recs], np.int8),
                        net=np.array([r["net"] for r in recs], bool),
                        acts_json=np.array([json.dumps(r["acts"]) for r in recs]),
                        run=np.array(run_of, np.int32))
    (out / f"runs_{k}.json").write_text(json.dumps(runs))
    tmp.replace(out / f"shard_{k}.npz")
    return len(recs), sum(r["victory"] for r in runs)


def main(search_cls=MacroSearch, prefix="S11SD", macro=MACRO):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--prefix", default=prefix)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--shards", type=int, default=56)
    ap.add_argument("--worlds", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--floor-w", type=float, default=MacroSearchConfig.floor_w, help="leaf weight of predicted final floor (/55)")
    ap.add_argument("--horizon", type=int, default=MacroSearchConfig.horizon)
    ap.add_argument("--value", default="", help="run-value checkpoint for the search leaves (default It-11 v1)")
    ap.add_argument("--only", default="", help="comma-separated shard ids or ranges (e.g. 28-41) to run on this machine")
    ap.add_argument("--macro", type=Path, default=macro, required=macro is None, help="macro ONNX package used as search prior and rollout policy")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = asdict(MacroSearchConfig(worlds=args.worlds, value=args.value, floor_w=args.floor_w, horizon=args.horizon))
    config = {**cfg, "n": args.n, "prefix": args.prefix, "macro": str(args.macro)}
    path = args.out / "config.json"
    if search_cls.swap_potions:
        config.update(shards=args.shards, swap_potions=True, conserve_potions=True)
        if hasattr(search_cls, "metadata"):
            config.update(search_cls.metadata(args.macro))
        if path.exists() and json.loads(path.read_text()) != config:
            ap.error("Refusing to mix different search settings in one directory")
    path.write_text(json.dumps(config))
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    only = set()
    for part in filter(None, args.only.split(",")):
        a, _, b = part.partition("-")
        only.update(range(int(a), int(b or a) + 1))
    jobs = [(k, seeds[k::args.shards], cfg, args.out, str(args.macro)) for k in range(min(args.shards, args.n))
            if not (args.out / f"shard_{k}.npz").exists() and (not only or k in only)]
    t0, nrec, nwin = time.time(), 0, 0
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (a, b) in enumerate(ex.map(partial(_worker, search_cls=search_cls), jobs)):
            nrec, nwin = nrec + a, nwin + b
            print(f"shard {i + 1}/{len(jobs)}: {nrec} decisions, {nwin} wins, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
