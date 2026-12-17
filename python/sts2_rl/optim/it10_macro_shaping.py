"""Iteration 10 macro: retrain on the frozen It-09 combat with an Act 3 Boss deck + relic potential.

Warm start: the It-08 macro (scale-3 deck-value shaping, seed 2, last.pt). Combat inside the env: the frozen
It-09 package. The It-08 potential is kept unchanged (its card values come from per-room scans and carry the
Act 1/2 and hallway signal). Its Act 3 Boss part was ~0 (no card significant at n=200); It-10 adds

  Phi_A3(s) = scale_a3 * w_act * [ sum_cards v_card(kind, upgraded) / k_copy  (Strength sources: 1/k_str)
                                   + n_smith_bonus + basics-removed bonus
                                   + sum_relics v_relic ]

  v_card, smith, basic removal: linear-probability start-fixed-effect estimates at the Act 3 Boss from 99K
      random deck edits on 1,542 real starts (it10_combo_effects), shrunk by their CI.
  Strength redundancy: the pair grid (it10_combo_pairs) shows strongly sub-additive pairs among Strength
      sources (Demon Form + Brimstone -0.67 logit, + Shuriken -0.39, Brimstone + Shuriken -0.36), so the k-th
      Strength source in the deck counts 1/k.
  v_relic ("relics" arm only): whole-run value from forcing each Act 3 Ancient option (it10_ancient_force,
      victories per screen vs the screen mean, n>=30, shrunk). Boss-fight relic values are NOT used: they
      did not transfer to whole runs (Sai +15% in the fight, -0.7% forced over whole runs).
  w_act = 0.5 in Acts 1-2 (future), 1.0 in Act 3; 0 after the run ends (potential-based, Ng et al. 1999).

Arms: control (It-08 potential only, retrained on It-09 combat), cards (+A3 card term), relics (+A3 card
and relic terms). Checkpoint rule: last.pt.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_macro_shaping --arm cards --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ..protocol import ROOT
from ..stage7_opt.train_7f_macro import train_7f_macro
from ..stage7_opt.train_7g_macro import Cycle7GMacroEnv
from .it08_macro_shaping import GAMMA, load_card_values

COMBAT = ROOT / "experiments" / "it09_combat_package"
INIT_IT08_MACRO = ROOT / "experiments" / "it08_macro_scale3" / "from_it07_seed_2" / "last.pt"
OUT_ROOT = ROOT / "experiments" / "it10_macro"
EFFECTS = ROOT / "experiments" / "it10_diag" / "combo_item_effects.json"
ANCIENT = ROOT / "experiments" / "it10_diag" / "ancient_force_act3.json"
STRENGTH = {"DemonForm", "Inflame", "Rupture", "Brimstone", "Shuriken", "Vajra", "Girya",
            "RedSkull", "Akabeko"}  # card kinds and relic kinds that add Strength
MON_SEEDS = [f"S10MMON{i}" for i in range(200)]
ARMS = ("control", "cards", "relics")


def _shrunk(m: float, se: float) -> float:
    return m * m * m / (m * m + se * se) if m else 0.0


def build_a3_values(with_relics: bool) -> dict[str, Any]:
    eff = json.loads(EFFECTS.read_text())["act3"]["effects"]
    cards, struct = {}, {}
    for name, b, se, _n in eff:
        if name.startswith("+card:"):
            cards[name[len("+card:"):]] = _shrunk(b, se)  # key "Kind" or "Kind+"
        elif not name.startswith("+relic:"):
            struct[name] = _shrunk(b, se)
    relics = {}
    if with_relics:
        for k, v in json.loads(ANCIENT.read_text())["relic_adv"].items():
            if v["n"] >= 30 and "se" in v:
                relics[k] = _shrunk(v["mean"], v["se"])
    return {"cards": cards, "smith": struct.get("smith", 0.0), "basic_rm": struct.get("-basic", 0.0), "relics": relics}


def _cfg_path(arm: str) -> Path:
    return OUT_ROOT / f"values_{arm}.json"


class It10ShapedMacroEnv(Cycle7GMacroEnv):
    """Reads its configuration from IT10_SHAPING_CFG so subprocess workers see the same values."""

    _cfg: dict[str, Any] | None = None

    @classmethod
    def cfg(cls) -> dict[str, Any]:
        if cls._cfg is None:
            cls._cfg = json.loads(Path(os.environ["IT10_SHAPING_CFG"]).read_text())
        return cls._cfg

    def _phi(self, st: dict[str, Any]) -> float:
        cfg = self.cfg()
        act = min(int(st.get("act_index", 0)), 2)
        deck = st.get("deck", [])
        # It-08 part (unchanged)
        seen: dict[str, int] = {}
        old = 0.0
        for c in deck:
            k = c.get("kind", "")
            v = cfg["it08_values"].get(k)
            if v is None:
                continue
            seen[k] = seen.get(k, 0) + 1
            old += v[act] / seen[k]
        tot = cfg["it08_scale"] * old
        a3 = cfg.get("a3")
        if a3:
            seen, n_str, val = {}, 0, 0.0
            n_basic = 0
            for c in deck:
                k = c.get("kind", "")
                if k in ("StrikeIronclad", "DefendIronclad"):
                    n_basic += 1
                    continue
                v = a3["cards"].get(k + ("+" if c.get("upgraded") else ""), a3["cards"].get(k))
                if v is None:
                    continue
                seen[k] = seen.get(k, 0) + 1
                w = 1.0 / seen[k]
                if k in STRENGTH and v > 0:
                    n_str += 1
                    w = min(w, 1.0 / n_str)
                val += w * v  # upgrade value is already in the "Kind+" estimate
            # basics removed relative to the 10-card starter (5 Strikes + 5 Defends)
            val += a3["basic_rm"] * max(0, 10 - n_basic)
            for r in st.get("relics", []):
                k = r.get("kind", "")
                v = a3["relics"].get(k)
                if v is None:
                    continue
                if k in STRENGTH and v > 0:
                    n_str += 1
                    v /= n_str
                val += v
            tot += cfg["a3_scale"] * (1.0 if act == 2 else 0.5) * val
        return tot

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


def write_cfg(arm: str, a3_scale: float) -> Path:
    cfg = {"arm": arm, "it08_values": load_card_values(future_w=0.5), "it08_scale": 3.0, "a3_scale": a3_scale,
           "a3": None if arm == "control" else build_a3_values(with_relics=(arm == "relics"))}
    p = _cfg_path(arm)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=1) + "\n")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=120000)
    ap.add_argument("--num-envs", type=int, default=10)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.1e-4)
    ap.add_argument("--ent-start", type=float, default=0.025)
    ap.add_argument("--a3-scale", type=float, default=3.0, help="same units/scale as the It-08 potential")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    p = write_cfg(args.arm, args.a3_scale)
    if args.show:
        a3 = json.loads(p.read_text())["a3"] or {}
        for key in ("cards", "relics"):
            r = sorted((a3.get(key) or {}).items(), key=lambda kv: -kv[1])
            print(key, len(r), "top", [(k, round(v, 3)) for k, v in r[:15]], "bottom", [(k, round(v, 3)) for k, v in r[-6:]])
        print("smith", a3.get("smith"), "basic_rm", a3.get("basic_rm"))
        return
    os.environ["IT10_SHAPING_CFG"] = str(p)
    train_7f_macro(
        seed=args.seed,
        init_mode=f"{args.arm}_from_it08",
        init_ckpt_override=INIT_IT08_MACRO,
        combat_pkg=COMBAT,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        eval_workers=args.eval_workers,
        lr=args.lr,
        ent_start=args.ent_start,
        env_cls=It10ShapedMacroEnv,
        out_root=OUT_ROOT,
        dev_seeds=MON_SEEDS,
        log_name=f"It10-Macro-{args.arm}",
    )


if __name__ == "__main__":
    main()
