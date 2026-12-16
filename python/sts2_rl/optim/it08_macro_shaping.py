"""Iteration 8 (It-08) macro: deck-value potential shaping on top of the It-07 macro env.

Diagnosis (experiments/it08_diag/card_value_rooms_v5.json): adding one card to the deck right before a
fight changes the win rate and the HP left by an amount that depends on the act and the room type.
Demon Form costs ~5% HP per hallway fight but adds +15% win rate at the Act 2 Boss; Offering and Bolas
help everywhere; the It-07 macro almost never picks any of them.

Shaping: a potential over the deck, Phi(s) = scale * sum_{card in deck} w_copy * V(card, act), added as
F = gamma * Phi(s') - Phi(s) (Ng et al. 1999), so the optimal policy is unchanged; it only gives the
critic an immediate, informed signal when a card enters or leaves the deck.

  u(card, act, room) = dWin + k_room * dHPend       (both measured, shrunk by their CI)
  V(card, act)       = sum_room N_room * u(card, act, room) for the current act
                       + future_w * the same sum for every later act
  k_Boss = 0.4: +20% HP at Boss entry ~ +8% Act 2 Boss win rate (resource test);
  k_Monster/Elite = 0.15: hallway HP is partly healed before the Boss.
  N_room per act: 6 Monster, 2 Elite, 1 Boss. The k-th copy of a card counts 1/k; |V| <= 0.5.

Cards without a measurement (basics, curses, statuses) are worth 0. Everything else matches It-07
(`Cycle7GMacroEnv`); warm start from the exported It-07 macro checkpoint; checkpoint rule: last.pt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import ROOT
from ..stage7_opt.train_7f_macro import train_7f_macro
from ..stage7_opt.train_7g_macro import S7G_COMBAT, Cycle7GMacroEnv

VALUES_JSON = ROOT / "experiments" / "it08_diag" / "card_value_rooms_v5.json"
INIT_IT07_MACRO = ROOT / "experiments" / "stage7g_macro" / "from_7f_seed_0" / "last.pt"
OUT_ROOT = ROOT / "experiments" / "it08_macro"
ACTS = ("OVERGROWTH", "HIVE", "GLORY")
N_ROOM = {"Monster": 6.0, "Elite": 2.0, "Boss": 1.0}
K_HP = {"Monster": 0.15, "Elite": 0.15, "Boss": 0.4}
GAMMA = 0.995
V_CLIP = 0.5  # one card can not swing the potential by more than half an Act Boss win
MON_SEEDS = [f"S8MMON{i}" for i in range(200)]


def _shrunk(stat: list[float]) -> float:
    """Mean shrunk toward 0 by its own uncertainty: m * m^2 / (m^2 + se^2)."""
    m, lo, hi = stat
    se = max(1e-9, (hi - lo) / 3.92)
    return m * m * m / (m * m + se * se)


def load_card_values(path: Path = VALUES_JSON, future_w: float = 0.5) -> dict[str, list[float]]:
    """card -> [V(card, act 0), V(card, act 1), V(card, act 2)] in win-probability units."""
    groups = json.loads(path.read_text())["groups"]
    per_act: dict[str, list[float]] = {}
    for ai, act in enumerate(ACTS):
        for room, n in N_ROOM.items():
            g = groups[f"{act}/{room}"]
            for card, s in g["cards"].items():
                u = _shrunk(s["win"]) + K_HP[room] * _shrunk(s["hp_end"])
                per_act.setdefault(card, [0.0, 0.0, 0.0])[ai] += n * u
    out: dict[str, list[float]] = {}
    for card, v in per_act.items():
        out[card] = [float(np.clip(v[a] + future_w * sum(v[a + 1:]), -V_CLIP, V_CLIP)) for a in range(3)]
    return out


class It08ShapedMacroEnv(Cycle7GMacroEnv):
    VALUES: dict[str, list[float]] = {}
    SCALE: float = 1.0

    def _phi(self, st: dict[str, Any]) -> float:
        act = min(int(st.get("act_index", 0)), 2)
        seen: dict[str, int] = {}
        tot = 0.0
        for c in st.get("deck", []):
            k = c.get("kind", "")
            v = self.VALUES.get(k)
            if v is None:
                continue
            seen[k] = seen.get(k, 0) + 1
            tot += v[act] / seen[k]
        return self.SCALE * tot

    def reset(self, *args, **kwargs):
        out = super().reset(*args, **kwargs)
        self._phi_prev = self._phi(self.raw_state)
        return out

    def step(self, action_idx: int):
        obs, rew, term, trunc, info = super().step(action_idx)
        phi_next = 0.0 if term else self._phi(self.raw_state)
        f = GAMMA * phi_next - self._phi_prev
        self._phi_prev = phi_next
        info = dict(info)
        info["phi_shaping"] = f
        return obs, rew + f, term, trunc, info


def show_values(top: int = 25) -> None:
    vals = load_card_values()
    for ai, act in enumerate(ACTS):
        ranked = sorted(vals.items(), key=lambda kv: -kv[1][ai])
        print(f"== {act}: top", [(k, round(v[ai], 3)) for k, v in ranked[:top]])
        print(f"   bottom", [(k, round(v[ai], 3)) for k, v in ranked[-8:]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=120000)
    ap.add_argument("--num-envs", type=int, default=10)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.1e-4)
    ap.add_argument("--ent-start", type=float, default=0.025)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--future-w", type=float, default=0.5)
    ap.add_argument("--timesteps-tag", default="", help="suffix for the output dir, e.g. _scale3")
    ap.add_argument("--show-values", action="store_true")
    args = ap.parse_args()
    if args.show_values:
        show_values()
        return
    It08ShapedMacroEnv.VALUES = load_card_values(future_w=args.future_w)
    It08ShapedMacroEnv.SCALE = args.scale
    train_7f_macro(
        seed=args.seed,
        init_mode="from_it07",
        init_ckpt_override=INIT_IT07_MACRO,
        combat_pkg=S7G_COMBAT,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        eval_workers=args.eval_workers,
        lr=args.lr,
        ent_start=args.ent_start,
        env_cls=It08ShapedMacroEnv,
        out_root=Path(str(OUT_ROOT) + args.timesteps_tag),
        dev_seeds=MON_SEEDS,
        log_name="It08-Macro",
    )


if __name__ == "__main__":
    main()
