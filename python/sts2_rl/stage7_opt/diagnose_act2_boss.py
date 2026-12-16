"""Act 2 Boss deep-dive: per-fight preparation vs outcome for a pure (0-search) Combat + Macro stack.

For every blind 3-Act seed this replays the run and records, for each Act 2 Boss fight:
HP / max HP / potions entering the fight, deck composition, max energy, the last Act 2
campfire choice, potions still held at death, and boss HP left. Also records the context
of every campfire Smith on a starter card (were better upgrade targets available?).

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.stage7_opt.diagnose_act2_boss \
        --combat-pkg experiments/stage7e_combat_package \
        --macro-pkg experiments/stage7f_macro_package \
        --out experiments/stage7g_diag/act2_boss_7f.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage6.protocol import load_stage6_seeds
from .train_7e_macro import Cycle5OnnxMacroPolicy

STARTERS = ("StrikeIronclad", "DefendIronclad")


def _deck_stats(deck: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "deck": float(len(deck)),
        "upg": float(sum(1 for c in deck if int(c.get("upgraded", 0)) > 0)),
        "strikes": float(sum(1 for c in deck if c.get("kind") == "StrikeIronclad")),
        "defends": float(sum(1 for c in deck if c.get("kind") == "DefendIronclad")),
        "powers": float(sum(1 for c in deck if c.get("card_type") == "Power")),
    }


def _potion_kinds(pots: list[Any]) -> list[str]:
    out = []
    for p in pots or []:
        out.append(p.get("kind", "?") if isinstance(p, dict) else str(p))
    return out


def run_act2_boss_diagnosis(
    *, combat_pkg: Path, macro_pkg: Path, n_seeds: int = 100, out_json: Path | None = None
) -> dict[str, Any]:
    seeds = load_stage6_seeds()["test"][:n_seeds]
    cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(package_dir=macro_pkg)

    fights: list[dict[str, Any]] = []
    smith_ctx: list[dict[str, Any]] = []
    act2_hallway_hp_loss: list[float] = []
    act2_fights: list[dict[str, Any]] = []
    potion_buys: Counter = Counter()
    act2_entry: list[dict[str, float]] = []
    loop_runs: list[str] = []

    with Combat() as eng:
        for sd in seeds:
            mp.reset_episode()
            st = eng.run_reset(sd)
            entered_a2 = False
            last_rest_a2: dict[str, Any] | None = None
            cur: dict[str, Any] | None = None  # current combat record
            ended = False
            for _ in range(4000):
                ph = st["phase"]
                act = int(st["act_index"])
                if act == 1 and not entered_a2:
                    entered_a2 = True
                    act2_entry.append({"hp": float(st["hp"]), "max_hp": float(st["max_hp"]), **_deck_stats(st["deck"])})

                if ph == "combat":
                    cs = st["combat"]
                    new_fight = cur is None or cur["encounter"] != cs.get("encounter") or cur.get("done")
                    if new_fight:
                        cur = {
                            "seed": sd,
                            "act": act,
                            "encounter": cs.get("encounter"),
                            "room": cs.get("room"),
                            "start_hp": int(cs["player"]["hp"]),
                            "max_hp": int(cs["player"]["max_hp"]),
                            "potions_start": _potion_kinds(cs.get("potions")),
                            "max_energy": int(cs.get("max_energy", 3)),
                            **_deck_stats(st.get("deck") or cs.get("deck") or []),
                            "last_rest_a2": last_rest_a2,
                            "done": False,
                        }
                    cur["last_cs"] = cs
                    if not cs.get("actions"):
                        break
                    st = eng.run_step(cp.act(cs))
                    if st["phase"] != "combat" or st["combat"].get("encounter") != cur["encounter"]:
                        lost = st["phase"] == "game_over"
                        lcs = cur.pop("last_cs")
                        en = lcs.get("enemies", [])
                        rem = sum(max(0, int(e["hp"])) for e in en)
                        mx = max(1, sum(max(1, int(e["max_hp"])) for e in en))
                        cur.update(
                            done=True,
                            won=not lost,
                            end_hp=0 if lost else int(st.get("hp", 0)),
                            potions_end=_potion_kinds(lcs.get("potions")) if lost else _potion_kinds(st.get("potions")),
                            enemy_hp_left_pct=rem / mx * 100.0 if lost else 0.0,
                            rounds=int(lcs.get("round", 0)),
                        )
                        if cur["act"] == 1:
                            act2_fights.append(
                                {k: cur[k] for k in ("seed", "room", "encounter", "start_hp", "end_hp", "won")}
                                | {"potions_used": max(0, len(cur["potions_start"]) - len(cur["potions_end"]))}
                            )
                            if cur["room"] == "Boss":
                                fights.append(dict(cur))
                            elif not lost:
                                act2_hallway_hp_loss.append(cur["start_hp"] - cur["end_hp"])
                    continue

                if act >= 3 or ph in ("victory", "game_over", "stopped"):
                    ended = True
                    break
                acts = st.get("actions", [])
                if not acts:
                    break
                a_idx = mp.act(st)
                chosen = acts[a_idx]
                atype = chosen.get("type", "")
                if act == 1 and ph == "shop":
                    potion_buys["shop_visits_with_potion_offer" if any(x.get("type") == "buy_potion" for x in acts) else "shop_visits_no_potion_offer"] += 1
                    if atype == "buy_potion":
                        potion_buys["bought"] += 1
                if act == 1 and chosen.get("reward_kind") == "potion" and atype in ("claim_reward", "skip_reward"):
                    potion_buys[f"reward_{atype}"] += 1
                    potion_buys[f"reward_{atype}_slots_full"] += int(len(st.get("potions", [])) >= int(st.get("potion_slots", 3)))
                if ph == "rest_site" and atype == "rest_option" and act == 1:
                    last_rest_a2 = {
                        "choice": chosen.get("kind"),
                        "hp_ratio": float(st["hp"]) / max(1.0, float(st["max_hp"])),
                        "act_floor": int(st.get("act_floor", 0)),
                    }
                if atype == "select_card":
                    purpose = str(chosen.get("purpose", "")).lower()
                    ck = (chosen.get("card") or {}).get("kind", "?")
                    if ("upgrade" in purpose or "smith" in purpose) and ck in STARTERS:
                        opts = [a for a in acts if a.get("type") == "select_card"]
                        alt = [
                            (a.get("card") or {}).get("kind")
                            for a in opts
                            if (a.get("card") or {}).get("kind") not in STARTERS
                        ]
                        smith_ctx.append(
                            {
                                "seed": sd,
                                "act": act,
                                "card": ck,
                                "n_options": len(opts),
                                "non_starter_options": len(alt),
                                "alternatives": sorted(set(a for a in alt if a)),
                            }
                        )
                st = eng.run_step(a_idx)
            if not ended:
                loop_runs.append(sd)

    won = [f for f in fights if f["won"]]
    lost = [f for f in fights if not f["won"]]

    def _avg(fs: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([f[key] for f in fs])) if fs else 0.0

    def _group(fs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(fs),
            "start_hp": _avg(fs, "start_hp"),
            "start_hp_ratio": float(np.mean([f["start_hp"] / max(1, f["max_hp"]) for f in fs])) if fs else 0.0,
            "max_hp": _avg(fs, "max_hp"),
            "potions_start": float(np.mean([len(f["potions_start"]) for f in fs])) if fs else 0.0,
            "deck": _avg(fs, "deck"),
            "upg": _avg(fs, "upg"),
            "strikes": _avg(fs, "strikes"),
            "defends": _avg(fs, "defends"),
            "powers": _avg(fs, "powers"),
            "max_energy": dict(Counter(f["max_energy"] for f in fs)),
            "rounds": _avg(fs, "rounds"),
        }

    by_boss: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for f in fights:
        by_boss[f["encounter"]][0 if f["won"] else 1] += 1
    died_with_potions = [f for f in lost if f["potions_end"]]
    rest_before = Counter(
        (f["last_rest_a2"] or {}).get("choice", "none") + ("_won" if f["won"] else "_lost") for f in fights
    )
    low_hp_smith = [
        f for f in fights if f["last_rest_a2"] and f["last_rest_a2"]["choice"] == "SMITH" and f["last_rest_a2"]["hp_ratio"] < 0.5
    ]
    hp_bins = {}
    for lo, hi in ((0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
        fs = [f for f in fights if lo <= f["start_hp"] / max(1, f["max_hp"]) < hi]
        hp_bins[f"{lo:.1f}-{min(hi, 1.0):.1f}"] = {"n": len(fs), "win_rate": (sum(f["won"] for f in fs) / len(fs)) if fs else None}

    report = {
        "combat_pkg": str(combat_pkg),
        "macro_pkg": str(macro_pkg),
        "n_seeds": len(seeds),
        "act2_entry": {k: float(np.mean([e[k] for e in act2_entry])) for k in act2_entry[0]} if act2_entry else {},
        "act2_hallway_avg_hp_loss_per_won_fight": float(np.mean(act2_hallway_hp_loss)) if act2_hallway_hp_loss else 0.0,
        "act2_boss": {
            "fights": len(fights),
            "win_rate": len(won) / max(1, len(fights)),
            "won": _group(won),
            "lost": _group(lost),
            "by_boss_won_lost": {k: v for k, v in sorted(by_boss.items())},
            "win_rate_by_start_hp_ratio": hp_bins,
            "lost_with_unused_potions": len(died_with_potions),
            "unused_potions_at_death": dict(Counter(p for f in died_with_potions for p in f["potions_end"]).most_common(10)),
            "last_act2_rest_choice": dict(rest_before),
            "smith_below_50pct_hp_before_boss": len(low_hp_smith),
        },
        "starter_smiths": {
            "n": len(smith_ctx),
            "with_non_starter_alternative": sum(1 for s in smith_ctx if s["non_starter_options"] > 0),
            "by_act": dict(Counter(s["act"] for s in smith_ctx)),
            "top_skipped_alternatives": dict(Counter(a for s in smith_ctx for a in s["alternatives"]).most_common(10)),
        },
        "act2_potion_flow": {
            "used_by_room": dict(Counter(f["room"] for f in act2_fights for _ in range(f["potions_used"]))),
            "fights_by_room": dict(Counter(f["room"] for f in act2_fights)),
            "used_by_room_boss_won": dict(Counter(f["room"] for f in act2_fights if f["room"] != "Boss" and f["seed"] in {x["seed"] for x in won} for _ in range(f["potions_used"]))),
            "used_by_room_boss_lost": dict(Counter(f["room"] for f in act2_fights if f["room"] != "Boss" and f["seed"] in {x["seed"] for x in lost} for _ in range(f["potions_used"]))),
            "shop_and_rewards": dict(potion_buys),
        },
        "non_terminating_runs": loop_runs,
        "fights": fights,
    }

    b = report["act2_boss"]
    print(f"=== ACT 2 BOSS DEEP-DIVE ({macro_pkg.name} + {combat_pkg.name}, N={len(seeds)}) ===")
    print(f"  Act 2 entry: {report['act2_entry']}")
    print(f"  Act 2 hallway HP loss per won fight: {report['act2_hallway_avg_hp_loss_per_won_fight']:.1f}")
    print(f"  Boss fights={b['fights']} win_rate={b['win_rate']*100:.1f}%")
    for g in ("won", "lost"):
        print(f"  [{g:4s}] {b[g]}")
    print(f"  By boss (won, lost): {b['by_boss_won_lost']}")
    print(f"  Win rate by start HP ratio: {b['win_rate_by_start_hp_ratio']}")
    print(f"  Lost with unused potions: {b['lost_with_unused_potions']}/{b['lost']['n']} -> {b['unused_potions_at_death']}")
    print(f"  Last Act 2 rest choice: {b['last_act2_rest_choice']} | SMITH <50% HP before boss: {b['smith_below_50pct_hp_before_boss']}")
    print(f"  Starter smiths: {report['starter_smiths']}")
    print(f"  Act 2 potion flow: {report['act2_potion_flow']}")
    print(f"  Non-terminating runs: {loop_runs}")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        save_json(report, out_json)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combat-pkg", type=Path, default=ROOT / "experiments" / "stage7e_combat_package")
    ap.add_argument("--macro-pkg", type=Path, default=ROOT / "experiments" / "stage7f_macro_package")
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run_act2_boss_diagnosis(combat_pkg=args.combat_pkg, macro_pkg=args.macro_pkg, n_seeds=args.n_seeds, out_json=args.out)


if __name__ == "__main__":
    main()
