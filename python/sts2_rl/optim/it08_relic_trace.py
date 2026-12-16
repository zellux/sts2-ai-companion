"""Iteration 8: which relics the It-07 macro is offered and which it takes (Ancient choices, shop, treasure).

For every non-combat screen with relic actions, records the offered relics, the chosen action, gold, act,
and whether the run was eventually won. Output: experiments/it08_diag/relic_trace_it07_{N}.json

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_relic_trace --n 1000
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor

from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
MACRO = ROOT / "experiments" / "stage7g_macro_package"
RELIC_TYPES = ("ancient_option", "buy_relic", "take_relic")


def _rk(a):
    return a.get("relic_kind") or (a.get("kind") if a.get("type") == "buy_relic" else None) or a.get("relic_id")


def _work(seeds):
    from combat import Combat

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    runs = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s)
            mp.reset_episode()
            screens = []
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
                rel = [(j, a) for j, a in enumerate(acts) if a.get("type") in RELIC_TYPES]
                if rel:
                    ch = acts[i]
                    screens.append({
                        "phase": ph, "act": int(st["act_index"]), "floor": int(st["total_floor"]),
                        "gold": int(st.get("gold", 0)), "hp_ratio": float(st.get("hp", 0)) / max(1, int(st.get("max_hp", 1))),
                        "offered": [[_rk(a), a.get("type"), a.get("price")] for j, a in rel],
                        "chosen_type": ch.get("type"), "chosen": _rk(ch) if ch.get("type") in RELIC_TYPES else None,
                        "other_types": sorted({a.get("type") for a in acts if a.get("type") not in RELIC_TYPES}),
                    })
                st = eng.run_step(i)
            runs.append({"seed": s, "victory": st.get("phase") == "victory", "act": int(st.get("act_index", 0)),
                         "relics": [r.get("kind") or r.get("id") for r in st.get("relics", [])], "screens": screens})
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefix", default="S8REL")
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    with ThreadPoolExecutor(args.workers) as ex:
        runs = [r for part in ex.map(_work, [seeds[k::args.workers] for k in range(args.workers)]) for r in part]
    out = ROOT / "experiments" / "it08_diag" / f"relic_trace_it07_{args.n}.json"
    out.write_text(json.dumps(runs))
    # Quick summary: per phase, offered -> taken counts
    stat = collections.defaultdict(lambda: [0, 0])
    for r in runs:
        for sc in r["screens"]:
            seen = set()
            for k, t, _ in sc["offered"]:
                if (k, sc["phase"]) in seen:
                    continue
                seen.add((k, sc["phase"]))
                stat[(sc["phase"], k)][0] += 1
                stat[(sc["phase"], k)][1] += int(sc["chosen"] == k)
    for ph in ("ancient", "shop", "treasure"):
        rows = sorted(((k, v) for (p, k), v in stat.items() if p == ph), key=lambda kv: -kv[1][0])
        print(f"== {ph}: {len(rows)} relics")
        print("  ", [(k, v[0], round(v[1] / v[0], 2)) for k, v in rows[:60]])
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
