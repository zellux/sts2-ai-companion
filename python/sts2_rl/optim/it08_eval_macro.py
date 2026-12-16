"""Iteration 8: whole-run dev evaluation of the shaped macro seeds vs the It-07 macro.

Each It-08 seed's last.pt (fixed rule, no argmax over checkpoints) is exported to ONNX and played with
Combat v5 on the same fresh dev seeds as the It-07 macro. Reports Act 1/2 clear and victory rates with
paired bootstrap CIs, plus offer -> take rates of the cards the deck-value potential rewards most.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_eval_macro --n 1000
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from ..stage7_opt.train_7f_macro import export_7f_macro_onnx

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
IT07 = ROOT / "experiments" / "stage7g_macro_package"
OUT = ROOT / "experiments" / "it08_macro"
WATCH = ("Offering", "Bolas", "PrimalForce", "CrimsonMantle", "GiantRock", "DemonForm", "Apotheosis",
         "FeelNoPain", "Barricade", "Rupture", "Purity")


def _play(pkg: Path, seeds: list[str]) -> list[dict[str, Any]]:
    from combat import Combat

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(pkg)
    out = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s)
            mp.reset_episode()
            offers: list[tuple[int, str, str, bool]] = []
            for _ in range(4000):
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
                i = mp.act(st)
                for j, a in enumerate(acts):
                    if a.get("type") in ("pick_card", "buy_card"):
                        k = (a.get("card") or {}).get("kind")
                        if k:
                            offers.append((int(st["act_index"]), str(st.get("total_floor")), k, j == i))
                st = eng.run_step(i)
            act = int(st.get("act_index", 0))
            won = st.get("phase") == "victory"
            screens: dict[tuple, bool] = collections.defaultdict(bool)
            for a, fl, k, t in offers:
                screens[(a, fl, k)] |= t
            out.append({
                "seed": s, "victory": won, "a1": won or act >= 1, "a2": won or act >= 2,
                "deck": [c.get("kind") for c in st.get("deck", [])],
                "offers": [[a, k, t] for (a, fl, k), t in screens.items()],
            })
    return out


def evaluate(pkg: Path, seeds: list[str], workers: int) -> list[dict[str, Any]]:
    chunks = [seeds[k::workers] for k in range(workers)]
    with ThreadPoolExecutor(workers) as ex:
        res = [r for part in ex.map(lambda ch: _play(pkg, ch), chunks) for r in part]
    order = {s: i for i, s in enumerate(seeds)}
    return sorted(res, key=lambda r: order[r["seed"]])


def summarize(eps: list[dict[str, Any]], base: list[dict[str, Any]] | None) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for m in ("a1", "a2", "victory"):
        x = np.array([float(e[m]) for e in eps])
        row[m] = float(x.mean())
        if base is not None:
            row[f"{m}_vs_it07"] = _paired_ci(x - np.array([float(e[m]) for e in base]))
    take: dict[str, list[int]] = {}
    for e in eps:
        for a, k, t in e["offers"]:
            if k in WATCH:
                d = take.setdefault(k, [0, 0])
                d[0] += 1
                d[1] += int(t)
    row["take_rate"] = {k: [v[1], v[0], round(v[1] / max(1, v[0]), 3)] for k, v in sorted(take.items())}
    row["avg_deck"] = float(np.mean([len(e["deck"]) for e in eps]))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prefix", default="S8MEVAL")
    ap.add_argument("--tag", default="", help="training dir suffix, e.g. _scale3")
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    arms = {"It-07 macro": IT07}
    for s in args.seeds:
        run_dir = Path(str(OUT) + args.tag)
        pkg = run_dir / f"pkg_seed_{s}"
        export_7f_macro_onnx(run_dir / f"from_it07_seed_{s}" / "last.pt", out_dir=pkg)
        arms[f"It-08{args.tag} seed {s} (last)"] = pkg
    rows, base = {}, None
    for name, pkg in arms.items():
        eps = evaluate(pkg, seeds, args.workers)
        if base is None:
            base = eps
            rows[name] = summarize(eps, None)
        else:
            rows[name] = summarize(eps, base)
        r = rows[name]
        ci = r.get("victory_vs_it07")
        print(f"[{name:20s}] A1={r['a1']*100:5.1f}% A2={r['a2']*100:5.1f}% V={r['victory']*100:4.1f}% deck={r['avg_deck']:.1f}"
              + (f" | dA2={r['a2_vs_it07']['mean']*100:+.1f}% [{r['a2_vs_it07']['ci95_low']*100:+.1f},{r['a2_vs_it07']['ci95_high']*100:+.1f}]"
                 f" dV={ci['mean']*100:+.1f}% [{ci['ci95_low']*100:+.1f},{ci['ci95_high']*100:+.1f}]" if ci else ""), flush=True)
        print("    take", {k: v[2] for k, v in r["take_rate"].items()}, flush=True)
    out = Path(str(OUT) + args.tag) / f"dev{args.n}_report.json"
    out.write_text(json.dumps({"n": args.n, "prefix": args.prefix, "rows": rows}, indent=2) + "\n")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
