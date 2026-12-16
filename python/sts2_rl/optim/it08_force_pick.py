"""Iteration 8: whole-run intervention - force the macro to take given cards whenever offered.

The deck test showed one Demon Form adds about +10% at Act 2 Bosses and +9% at Act 3 Bosses for
Combat v5, yet the It-07 macro never takes it (0 of 103 offers in 400 runs). This checks whether
the single-fight gain carries over to whole runs before building any training around it.

Arms (paired, same seeds): It-07 macro as is vs It-07 macro + "always take <cards> when offered"
(card reward pick or affordable shop purchase). Everything else is unchanged.

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_force_pick --n 1000 \
        --out experiments/it08_diag/force_demonform_dev1000.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from ..eval import _paired_ci, save_json
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from .it08_crab import IT07_COMBAT, IT07_MACRO


class ForcePickMacro:
    """Wraps a macro policy; takes any offered card in `cards` (reward pick or affordable buy)."""

    def __init__(self, base, cards: set[str]):
        self.base, self.cards = base, cards
        self.forced = 0

    def reset_episode(self, *args, **kwargs):
        return self.base.reset_episode(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def act(self, st: dict[str, Any]) -> int:
        idx = self.base.act(st)  # keep the base policy's internal state (guard) in sync
        gold = st.get("gold")
        for j, a in enumerate(st.get("actions") or []):
            if a.get("type") not in ("pick_card", "buy_card"):
                continue
            if (a.get("card") or {}).get("kind") not in self.cards:
                continue
            if a["type"] == "buy_card" and gold is not None and a.get("price", 0) > gold:
                continue
            if j != idx:
                self.forced += 1
            return j
        return idx


def _metrics(eps: list[dict[str, Any]]) -> dict[str, Any]:
    eps = sorted(eps, key=lambda e: e["seed"])
    a1 = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in eps])
    a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in eps])
    v = np.array([1.0 if e["cleared"] else 0.0 for e in eps])
    return {"n": len(eps), "act1": float(a1.mean()), "act2": float(a2.mean()), "victories": int(v.sum()),
            "avg_floor": float(np.mean([e["total_floor"] for e in eps])),
            "timeouts": sum(1 for e in eps if e.get("phase") not in ("victory", "game_over")),
            "_a1": a1, "_a2": a2, "_v": v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--prefix", default="S8RUN")
    ap.add_argument("--cards", nargs="+", default=["DemonForm"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds = [f"{a.prefix}{i}" for i in range(a.n)]
    combat = lambda: Stage2OnnxCombatPolicy(package_dir=IT07_COMBAT, conserve_potions=True)  # noqa: E731
    arms = {
        "It-07 macro": lambda: Cycle5OnnxMacroPolicy(IT07_MACRO),
        f"It-07 macro + always take {'/'.join(a.cards)}": lambda: ForcePickMacro(Cycle5OnnxMacroPolicy(IT07_MACRO), set(a.cards)),
    }
    rows, base = {}, None
    for name, mf in arms.items():
        rep = evaluate_run_policy(seeds, combat, mf, name=name, target_acts=3, num_workers=a.workers)
        m = _metrics(rep["episodes"])
        if base is None:
            base = m
        d = {k: _paired_ci(m[f"_{k}"] - base[f"_{k}"]) for k in ("a1", "a2", "v")}
        rows[name] = {**{k: v for k, v in m.items() if not k.startswith("_")},
                      **{f"d_{k}": [c["mean"], c["ci95_low"], c["ci95_high"]] for k, c in d.items()}}
        print(f"[{name}] A1={m['act1']*100:.1f}% A2={m['act2']*100:.1f}% V={m['victories']} flr={m['avg_floor']:.2f} "
              f"to={m['timeouts']} | dA1={d['a1']['mean']*100:+.1f}% [{d['a1']['ci95_low']*100:+.1f}, {d['a1']['ci95_high']*100:+.1f}] "
              f"dA2={d['a2']['mean']*100:+.1f}% [{d['a2']['ci95_low']*100:+.1f}, {d['a2']['ci95_high']*100:+.1f}] "
              f"dV={d['v']['mean']*100:+.1f}% [{d['v']['ci95_low']*100:+.1f}, {d['v']['ci95_high']*100:+.1f}]", flush=True)
    save_json({"n": a.n, "prefix": a.prefix, "cards": a.cards, "rows": rows}, a.out)


if __name__ == "__main__":
    main()
