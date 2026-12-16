"""Stage 7G Macro: Boss-readiness shaping on top of the 7F loop-proof macro env, trained with Combat v5.

Changes vs 7F (`Cycle6MacroEnv`), all from the 7F/7G Act 2 Boss deep-dive (`diagnose_act2_boss.py`):
  1. Starter Smith is now symmetric with a good Smith: upgrading Strike/Defend while a non-starter card
     was offered costs -0.08 (was -0.03 vs +0.08 for a good upgrade). 7F/7G smithed starters 29-32 times
     per 100 runs, every time with a better option (Bash, Thunderclap, Anger, ...).
  2. Boss readiness: entering the Act 2 or Act 3 Boss fight pays up to +0.15 for HP
     (`0.15 * clip((hp/max_hp - 0.6) / 0.4, 0, 1)`). Act 2 Boss win rate was 57% at >= 80% HP vs 11% at
     40-60%. Kept far below the Act clear rewards (+1.2 / +0.5) so it only guides credit assignment.
  3. No HP term on Victory: the base env paid `+0.30 * hp_ratio` after the final Boss, where HP is worthless.
  4. Look once, then decide: the `CampfireLoopGuard` mask (no re-opening SMITH / shop removal after a
     cancel in the same room) is applied to the training action mask too, so training matches
     evaluation. Loops are impossible by rule, so a cancel only costs -0.01 (was -0.08).

Same model size; warm-starts from the 7F macro. Uses the 7G Combat v5 package in every fight.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import ROOT
from .train_7e_macro import CampfireLoopGuard
from .train_7f_macro import Cycle6MacroEnv, export_7f_macro_onnx, train_7f_macro

STARTERS = ("StrikeIronclad", "DefendIronclad")
S7G_COMBAT = ROOT / "experiments" / "stage7g_combat_package"
INIT_7F_MACRO = ROOT / "experiments" / "stage7f_macro" / "from_7e_seed_0" / "best.pt"
DEV_SEEDS = [f"S7GDEV{i}" for i in range(200)]


class _BossEntryRecorder:
    """Wraps the combat policy and records HP at the first decision of each Act 2/3 Boss fight."""

    def __init__(self, inner, env: "Cycle7GMacroEnv"):
        self._inner = inner
        self._env = env
        self.events: list[dict[str, float]] = []
        self._seen: set[tuple[int, str]] = set()

    def reset(self) -> None:
        self.events.clear()
        self._seen.clear()

    def act(self, cs: dict[str, Any]) -> int:
        if cs.get("room") == "Boss":
            act = int(self._env.raw_state.get("act_index", 0))
            key = (act, str(cs.get("encounter")))
            if act >= 1 and key not in self._seen:
                self._seen.add(key)
                p = cs["player"]
                self.events.append({"act": act, "hp_ratio": float(p["hp"]) / max(1.0, float(p["max_hp"]))})
        return self._inner.act(cs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class Cycle7GMacroEnv(Cycle6MacroEnv):
    def __init__(self, *, combat_pkg: Path, conserve_potions: bool = True, seed_offset: int = 0):
        super().__init__(combat_pkg=combat_pkg, conserve_potions=conserve_potions, seed_offset=seed_offset)
        self.combat_policy = _BossEntryRecorder(self.combat_policy, self)
        self.guard = CampfireLoopGuard()

    def reset(self, *args, **kwargs):
        self.combat_policy.reset()
        self.guard.reset()
        return super().reset(*args, **kwargs)

    def _apply_guard(self, obs):
        bad = self.guard.mask(self.raw_state)
        if bad is not None:
            m = obs["action_mask"].copy()
            m[: len(bad)][bad] = False
            obs["action_mask"] = m
        return obs

    def _advance(self):
        obs, rew, term, trunc, info = super()._advance()
        for ev in self.combat_policy.events:
            rew += 0.15 * float(np.clip((ev["hp_ratio"] - 0.6) / 0.4, 0.0, 1.0))
        self.combat_policy.events.clear()
        if term and info.get("victory"):
            st = self.raw_state
            rew -= 0.30 * float(st.get("hp", 0)) / max(1.0, float(st.get("max_hp", 80)))
        if not (term or trunc):
            obs = self._apply_guard(obs)
        return obs, rew, term, trunc, info

    def step(self, action_idx: int):
        acts = self.raw_state.get("actions", [])
        chosen = acts[action_idx]
        self.guard.observe(self.raw_state, action_idx)
        extra = 0.0
        if chosen.get("type") in ("cancel_select", "deselect_card"):
            extra += 0.07  # 7F charges -0.08; looking once then cancelling now costs only -0.01
        if chosen.get("type") == "select_card":
            purpose = str(chosen.get("purpose", "")).lower()
            ck = (chosen.get("card") or {}).get("kind", "")
            if ("upgrade" in purpose or "smith" in purpose) and ck in STARTERS:
                offered = [
                    (a.get("card") or {}).get("kind")
                    for a in acts
                    if a.get("type") == "select_card"
                ]
                if any(k and k not in STARTERS for k in offered):
                    extra += -0.05  # 7F already applies -0.03 -> total -0.08
        obs, rew, term, trunc, info = super().step(action_idx)
        return obs, rew + extra, term, trunc, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=120000)
    ap.add_argument("--num-envs", type=int, default=12)
    ap.add_argument("--eval-workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.1e-4)
    ap.add_argument("--ent-start", type=float, default=0.025)
    ap.add_argument("--export-ckpt", type=Path, default=None)
    args = ap.parse_args()
    if args.export_ckpt is not None:
        import json

        out_dir = ROOT / "experiments" / "stage7g_macro_package"
        manifest = export_7f_macro_onnx(args.export_ckpt, out_dir=out_dir)
        manifest["stage"] = "stage7g-boss-readiness-macro"
        manifest["combat_package"] = str(S7G_COMBAT.relative_to(ROOT))
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return
    train_7f_macro(
        seed=args.seed,
        init_mode="from_7f",
        init_ckpt_override=INIT_7F_MACRO,
        combat_pkg=S7G_COMBAT,
        total_timesteps=args.timesteps,
        num_envs=args.num_envs,
        eval_workers=args.eval_workers,
        lr=args.lr,
        ent_start=args.ent_start,
        env_cls=Cycle7GMacroEnv,
        out_root=ROOT / "experiments" / "stage7g_macro",
        dev_seeds=DEV_SEEDS,
        log_name="7G-Macro",
    )


if __name__ == "__main__":
    main()
