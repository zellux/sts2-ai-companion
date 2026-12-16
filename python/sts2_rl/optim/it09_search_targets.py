"""Iteration 9: search-improved training targets on real Elite/Boss fight starts.

Replays each harvested fight start with Combat v5 + reproducible search and records, at every decision:
  * the encoded observation (Stage2Encoder, Combat v5 protocol) and the legal-action mask,
  * whether search ran, the action it chose, its root candidates and their search values,
  * the prior policy probabilities,
  * the fight outcome (won, HP left).
Decisions where search did not run (prior >= conf threshold) are kept with probability `keep_plain`
as anchors. Output: one compressed .npz shard per worker + a JSON summary.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_search_targets \
      --cases experiments/it09_data/harvest_train.json --out experiments/it09_data/targets_train
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import ROOT
from ..stage2.env import OBS_KEYS
from ..stage7_opt.infoset_search import SearchConfig

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
TEACHER = SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=math.inf, conf_thresh=0.90, hp_penalty_coef=0.0)
# Stronger teacher from the ceiling test (it09_search_ceiling): search every decision, 6 candidates, 24 worlds.
# Depth stays 18 (depth 48 added nothing). ~80% vs 77.3% for TEACHER on the 1,940 dev starts.
TEACHERS = {
    "cur": TEACHER,
    "strong": SearchConfig(top_b=6, worlds=24, rollout_depth=18, budget_ms=math.inf, conf_thresh=1.01, hp_penalty_coef=0.0),
}


def _case_seed(c: dict[str, Any], i: int) -> int:
    return zlib.crc32(f"{c['run_seed']}|{c['encounter']}|{i}".encode()) & 0x7FFFFFFF


def _shard_paths(out_dir: Path, shard: int, pad: int) -> tuple[Path, Path]:
    stem = f"shard_{shard:0{pad}d}"
    return out_dir / f"{stem}.npz", out_dir / f"{stem}.meta.json"


def _worker(args) -> dict[str, Any]:
    shard, pad, cases, out_dir_s, keep_plain, combat_pkg, teacher, resume = args
    out_dir = Path(out_dir_s)
    npz_path, meta_path = _shard_paths(out_dir, shard, pad)
    if resume and npz_path.exists() and meta_path.exists():
        res = json.loads(meta_path.read_text())
        res["resumed"] = True
        return res

    from combat import Combat

    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    rng = np.random.default_rng(shard)
    rows: dict[str, list] = {k: [] for k in OBS_KEYS}
    meta = {k: [] for k in ("case", "searched", "target", "prior_top", "n_act", "cand_idx", "cand_val", "won", "act", "boss")}
    fights = []
    cfg = TEACHERS[teacher]
    n_cand = max(4, cfg.top_b)
    with Combat() as eng:
        pol = InfosetSearchPolicy(eng, package_dir=combat_pkg, config=cfg, conserve_potions=True)
        enc = pol.policy.encoder
        for ci, c in cases:
            seed = _case_seed(c, ci)
            pol.reset_episode(seed)
            pol.set_act(("OVERGROWTH", "HIVE", "GLORY").index(c["act"]))
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"],
                           max_energy=c.get("max_energy", 3), deck=c["deck"], relics=c["relics"], potions=c["potions"])
            start = len(meta["case"])
            for _ in range(400):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                a = pol.act(st)
                ls = pol.last_search
                keep = ls is not None or rng.random() < keep_plain
                if keep and pol.policy._can_encode(st):
                    obs = enc.encode(st, validate=False)
                    for k in OBS_KEYS:
                        rows[k].append(obs[k])
                    cand_idx = np.full(n_cand, -1, np.int16)
                    cand_val = np.zeros(n_cand, np.float32)
                    if ls is not None:
                        k = min(n_cand, len(ls["cands"]))
                        cand_idx[:k] = ls["cands"][:k]
                        cand_val[:k] = ls["cand_vals"][:k]
                    meta["case"].append(ci)
                    meta["searched"].append(ls is not None)
                    meta["target"].append(a)
                    meta["prior_top"].append(ls["best_prior"] if ls is not None else a)
                    meta["n_act"].append(len(st["actions"]))
                    meta["cand_idx"].append(cand_idx)
                    meta["cand_val"].append(cand_val)
                    meta["act"].append(("OVERGROWTH", "HIVE", "GLORY").index(c["act"]))
                    meta["boss"].append(c["room"] == "Boss")
                st = eng.step(a)
            won = st["status"] == "won"
            meta["won"].extend([won] * (len(meta["case"]) - start))
            fights.append({"case": ci, "act": c["act"], "room": c["room"], "encounter": c["encounter"], "won": won,
                           "hp_end": int(st.get("player", {}).get("hp", 0)) if won else 0})
    out = {f"obs_{k}": np.stack(v) for k, v in rows.items() if v}
    out.update({k: np.array(v) for k, v in meta.items()})
    tmp_npz = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **out)
    os.replace(tmp_npz, npz_path)
    res = {"shard": shard, "cases": len(cases), "decisions": len(meta["case"]), "searched": int(np.sum(meta["searched"])),
           "overrides": int(sum(1 for s, t, p in zip(meta["searched"], meta["target"], meta["prior_top"]) if s and t != p)),
           "fights": fights}
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_meta.write_text(json.dumps(res))
    os.replace(tmp_meta, meta_path)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--shards", type=int, default=0, help="number of output shards (default: workers; use >workers for resumable progress)")
    ap.add_argument("--resume", action="store_true", help="skip shards that already have .npz + .meta.json on disk")
    ap.add_argument("--keep-plain", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--combat-pkg", type=Path, default=COMBAT)
    ap.add_argument("--teacher", default="cur", choices=sorted(TEACHERS))
    args = ap.parse_args()
    cases = json.loads(args.cases.read_text())
    if args.limit:
        cases = cases[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, args.shards or args.workers)
    pad = max(2, len(str(n_shards - 1)))
    idx = list(enumerate(cases))
    jobs = [(w, pad, idx[w::n_shards], str(args.out), args.keep_plain, args.combat_pkg, args.teacher, args.resume)
            for w in range(n_shards) if idx[w::n_shards]]
    t0 = time.perf_counter()
    res = []
    done_cases, fresh_cases = 0, 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            res.append(r)
            done_cases += r.get("cases", len(r["fights"]))
            if not r.get("resumed"):
                fresh_cases += r.get("cases", len(r["fights"]))
            if len(jobs) > args.workers and (k % max(1, args.workers // 2) == 0 or k == len(jobs)):
                el = time.perf_counter() - t0
                rem = (len(cases) - done_cases) * (el / max(1, fresh_cases)) if fresh_cases else 0.0
                print(f"[progress] shards={k}/{len(jobs)} cases={done_cases}/{len(cases)} elapsed={el/60:.1f}m eta={rem/60:.1f}m",
                      flush=True)
    res.sort(key=lambda r: r["shard"])
    fights = [f for r in res for f in r["fights"]]
    summ = {"cases": len(cases), "decisions": sum(r["decisions"] for r in res), "searched": sum(r["searched"] for r in res),
            "overrides": sum(r["overrides"] for r in res), "combat_pkg": str(Path(args.combat_pkg).resolve().relative_to(ROOT)),
            "teacher_name": args.teacher,
            "teacher": {k: (str(v) if isinstance(v, float) and math.isinf(v) else v)
                        for k, v in TEACHERS[args.teacher].__dict__.items() if k != "only_rooms"}}
    by = {}
    for f in fights:
        d = by.setdefault(f"{f['act']}/{f['room']}", [0, 0])
        d[0] += 1
        d[1] += int(f["won"])
    summ["win_by_group"] = {k: [v[1], v[0], round(v[1] / v[0], 3)] for k, v in sorted(by.items())}
    (args.out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    (args.out / "fights.json").write_text(json.dumps(fights))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
