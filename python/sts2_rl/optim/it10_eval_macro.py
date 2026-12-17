"""Iteration 10: 1000-run dev evaluation of the It-10 macro arms vs the It-08 macro (all on It-09 combat, pure).

Each arm/seed's last.pt (fixed rule) is exported to ONNX and played on the same fresh dev seeds, one process
per worker. Reports Act 1/2 clear, Act 3 Boss reached / won, victories with paired bootstrap CIs vs the It-08
macro, deck size, and take rates of the cards and Ancient relics the Act 3 potential rewards most.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_eval_macro --n 1000
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "it09_combat_package"
IT08 = ROOT / "experiments" / "it08_macro_package"
OUT = ROOT / "experiments" / "it10_macro"
WATCH_CARDS = ("DemonForm", "CrimsonMantle", "Break", "Aggression", "Rupture", "Offering", "FightMe", "PrimalForce")
WATCH_RELICS = ("Crossbow", "Sai", "SneckoEye", "LoomingFruit", "LordsParasol", "Fiddle", "MeatCleaver", "WarHammer")


def _play(args):
    pkg, seeds = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(Path(pkg))
    out = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s)
            mp.reset_episode()
            offers: dict[tuple, bool] = {}
            a3_boss = None
            for _ in range(4000):
                ph = st["phase"]
                if ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    c = st["combat"]
                    if not c.get("actions"):
                        break
                    if int(st.get("act_index", 0)) == 2 and str(c.get("encounter", "")).endswith("_BOSS"):
                        a3_boss = False
                    st = eng.run_step(cp.act(c))
                    continue
                acts = st.get("actions") or []
                if not acts:
                    break
                i = mp.act(st)
                for j, a in enumerate(acts):
                    t = a.get("type")
                    if t in ("pick_card", "buy_card"):
                        k = (a.get("card") or {}).get("kind")
                    elif t == "ancient_option":
                        k = a.get("relic_kind")
                    else:
                        continue
                    if k:
                        key = (int(st["act_index"]), st.get("total_floor"), k)
                        offers[key] = offers.get(key, False) or (j == i)
                st = eng.run_step(i)
            act = int(st.get("act_index", 0))
            won = st.get("phase") == "victory"
            out.append({"seed": s, "victory": won, "a1": won or act >= 1, "a2": won or act >= 2,
                        "a3_boss_reached": won or a3_boss is not None, "floor": st.get("total_floor"),
                        "deck": len(st.get("deck", [])), "offers": [[k[2], v] for k, v in offers.items()]})
    return out


def evaluate(pkg: Path, seeds: list[str], workers: int) -> list[dict[str, Any]]:
    chunks = [seeds[k::workers] for k in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        res = [r for part in ex.map(_play, [(str(pkg), ch) for ch in chunks]) for r in part]
    order = {s: i for i, s in enumerate(seeds)}
    return sorted(res, key=lambda r: order[r["seed"]])


def summarize(eps, base):
    row: dict[str, Any] = {}
    for m in ("a1", "a2", "a3_boss_reached", "victory"):
        x = np.array([float(e[m]) for e in eps])
        row[m] = float(x.mean())
        if base is not None:
            row[f"{m}_vs_it08"] = _paired_ci(x - np.array([float(e[m]) for e in base]))
    reached = [e for e in eps if e["a3_boss_reached"]]
    row["a3_boss_win"] = float(np.mean([e["victory"] for e in reached])) if reached else 0.0
    row["avg_floor"] = float(np.mean([e["floor"] or 0 for e in eps]))
    row["avg_deck"] = float(np.mean([e["deck"] for e in eps]))
    take = collections.defaultdict(lambda: [0, 0])
    for e in eps:
        for k, t in e["offers"]:
            if k in WATCH_CARDS or k in WATCH_RELICS:
                take[k][0] += 1
                take[k][1] += int(t)
    row["take_rate"] = {k: [v[1], v[0], round(v[1] / max(1, v[0]), 3)] for k, v in sorted(take.items())}
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--arms", default="control,cards,relics")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prefix", default="S10MEVAL")
    ap.add_argument("--extra", nargs="*", default=[], help="name=pkg_dir pairs evaluated as additional arms")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    from ..stage7_opt.train_7f_macro import export_7f_macro_onnx

    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    arms = {"It-08 macro": IT08}
    for a in args.arms.split(","):
        for s in args.seeds:
            ck = OUT / f"{a}_from_it08_seed_{s}" / "last.pt"
            if not ck.exists():
                print("missing", ck)
                continue
            pkg = OUT / f"pkg_{a}_seed_{s}"
            if not (pkg / "model.onnx").exists():
                export_7f_macro_onnx(ck, out_dir=pkg)
            arms[f"{a} seed {s}"] = pkg
    for kv in args.extra:
        k, v = kv.split("=", 1)
        arms[k] = ROOT / v
    rows, base = {}, None
    for name, pkg in arms.items():
        eps = evaluate(pkg, seeds, args.workers)
        rows[name] = summarize(eps, base)
        if base is None:
            base = eps
        r = rows[name]
        d = r.get("victory_vs_it08")
        d2 = r.get("a2_vs_it08")
        print(f"[{name:16s}] A1={r['a1']*100:5.1f}% A2={r['a2']*100:5.1f}% A3B-reach={r['a3_boss_reached']*100:5.1f}% "
              f"A3B-win={r['a3_boss_win']*100:5.1f}% V={r['victory']*100:4.1f}% flr={r['avg_floor']:.2f} deck={r['avg_deck']:.1f}"
              + (f" | dA2={d2['mean']*100:+.1f}% [{d2['ci95_low']*100:+.1f},{d2['ci95_high']*100:+.1f}]"
                 f" dV={d['mean']*100:+.1f}% [{d['ci95_low']*100:+.1f},{d['ci95_high']*100:+.1f}]" if d else ""), flush=True)
        print("    take", {k: v[2] for k, v in r["take_rate"].items()}, flush=True)
    out = args.out or OUT / f"dev{args.n}_report.json"
    out.write_text(json.dumps({"n": args.n, "prefix": args.prefix, "rows": rows}, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
