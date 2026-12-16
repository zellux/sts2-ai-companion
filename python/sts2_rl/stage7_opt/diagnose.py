"""Reusable 15-second Forensic Diagnostic CLI for the Diagnose -> Fix -> Verify Optimization Flywheel.

Runs a Combat ONNX + Macro ONNX pair across the locked 100 blind 3-Act seeds and outputs:
  1. Act 1 / Act 2 / 3-Act Victory funnel + floor distribution of deaths
  2. Boss-door readiness (Avg HP, Potions, Max Energy, Boss HP % remaining, Turns survived)
  3. Action-level X-ray (exact cards Smithed, exact cards Removed, Card Pick/Skip %, Ancient/Boss relics)
  4. Vocabulary blind-spot scanner (all __UNKNOWN__ relics, powers, and cards encountered)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage6.protocol import load_stage6_seeds
from .protocol_7c import load_or_build_7c_combat_protocol
from .train_7c_macro import Semantic7COnnxMacroPolicy
from .train_7d_macro import DeckQuality7DOnnxMacroPolicy


def run_forensic_diagnosis(
    *,
    combat_pkg: Path,
    macro_pkg: Path,
    macro_kind: str = "7d",
    n_seeds: int = 100,
    out_json: Path | None = None,
) -> dict[str, Any]:
    seeds = load_stage6_seeds()["test"][:n_seeds]
    cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
    proto = cp.protocol

    if macro_kind == "7c":
        mp = Semantic7COnnxMacroPolicy(package_dir=macro_pkg)
    elif macro_kind == "7d":
        mp = DeckQuality7DOnnxMacroPolicy(package_dir=macro_pkg)
    elif macro_kind == "7e":
        from .train_7e_macro import Cycle5OnnxMacroPolicy

        mp = Cycle5OnnxMacroPolicy(package_dir=macro_pkg)
    else:
        raise ValueError(f"Unsupported macro_kind: {macro_kind}")

    known_cards = set(proto.card_to_idx.keys())
    known_relics = set(proto.relic_to_idx.keys())
    known_powers = set(proto.power_to_idx.keys())
    # Also track macro's own relic vocab (may differ if macro expanded separately)
    macro_proto = getattr(mp.encoder, "s2", None) or getattr(mp.encoder, "protocol", proto)
    macro_known_relics = set(macro_proto.relic_to_idx.keys())

    unk_cards = Counter()
    unk_relics_combat = Counter()
    unk_relics_macro = Counter()
    unk_powers = Counter()

    smithed_cards = Counter()
    removed_cards = Counter()
    rest_choices = {0: Counter(), 1: Counter(), 2: Counter()}
    pick_choices = {0: Counter(), 1: Counter(), 2: Counter()}
    shop_choices = {0: Counter(), 1: Counter(), 2: Counter()}
    ancient_offered = Counter()
    ancient_picked = Counter()
    boss_relics_picked = Counter()

    deaths_by_act_enc = {0: Counter(), 1: Counter(), 2: Counter()}
    act3_death_floors = Counter()
    act2_boss_deaths: list[dict[str, Any]] = []
    act3_boss_deaths: list[dict[str, Any]] = []
    entry_stats: dict[int, list[dict[str, float]]] = {1: [], 2: []}
    act3_energies = Counter()

    a1_clears = 0
    a2_clears = 0
    victories = 0
    floors: list[int] = []

    with Combat() as eng:
        for sd in seeds:
            mp.reset_episode()
            st = eng.run_reset(sd)
            seen_act = set()
            seen_a3_e = False
            last_combat = None
            last_combat_start = None

            for _ in range(3000):
                ph = st["phase"]
                act = int(st["act_index"])
                for r in st.get("relics", []):
                    rk = r.get("kind", "")
                    if rk and rk not in known_relics:
                        unk_relics_combat[rk] += 1
                    if rk and rk not in macro_known_relics:
                        unk_relics_macro[rk] += 1

                if act in (1, 2) and act not in seen_act:
                    seen_act.add(act)
                    deck = st.get("deck", [])
                    entry_stats[act].append(
                        {
                            "deck": float(len(deck)),
                            "upg": float(sum(1 for c in deck if int(c.get("upgraded", 0)) > 0)),
                            "strikes": float(sum(1 for c in deck if c.get("kind") == "StrikeIronclad")),
                            "defends": float(sum(1 for c in deck if c.get("kind") == "DefendIronclad")),
                            "powers": float(sum(1 for c in deck if c.get("card_type") == "Power")),
                            "skills": float(sum(1 for c in deck if c.get("card_type") == "Skill")),
                            "attacks": float(sum(1 for c in deck if c.get("card_type") == "Attack")),
                            "relics": float(len(st.get("relics", []))),
                            "hp": float(st.get("hp", 0)),
                        }
                    )

                if act >= 3 or ph in ("victory", "game_over", "stopped"):
                    cleared = act >= 3 or ph == "victory"
                    if act >= 1 or cleared:
                        a1_clears += 1
                    if act >= 2 or cleared:
                        a2_clears += 1
                    if cleared:
                        victories += 1
                    floors.append(int(st.get("total_floor", 0)))
                    if ph == "game_over" and last_combat is not None:
                        enc = last_combat.get("encounter", "?")
                        room = last_combat.get("room", "?")
                        deaths_by_act_enc[min(2, act)][enc] += 1
                        enemies = last_combat.get("enemies", [])
                        rem_hp = sum(max(0, int(e["hp"])) for e in enemies)
                        max_hp_e = max(1, sum(max(1, int(e["max_hp"])) for e in enemies))
                        rec = {
                            "seed": sd,
                            "encounter": enc,
                            "start_hp": last_combat_start["hp"] if last_combat_start else 0,
                            "potions": last_combat_start["potions"] if last_combat_start else 0,
                            "max_energy": last_combat_start["max_energy"] if last_combat_start else 3,
                            "deck": len(st.get("deck", [])),
                            "upg": sum(1 for c in st.get("deck", []) if int(c.get("upgraded", 0)) > 0),
                            "boss_hp_left_pct": rem_hp / max_hp_e * 100.0,
                            "turns": int(last_combat.get("round", 0)),
                        }
                        if act == 2:
                            act3_death_floors[int(st.get("act_floor", 0))] += 1
                            if room == "Boss":
                                act3_boss_deaths.append(rec)
                        elif act == 1 and room == "Boss":
                            act2_boss_deaths.append(rec)
                    break

                if ph == "combat":
                    cs = st["combat"]
                    if act == 2 and not seen_a3_e:
                        seen_a3_e = True
                        act3_energies[int(cs.get("max_energy", 3))] += 1
                    for c in cs.get("hand", []):
                        ck = c.get("kind", "")
                        if ck and ck not in known_cards:
                            unk_cards[ck] += 1
                    for pw in cs["player"].get("powers", []):
                        pk = pw[0] if isinstance(pw, (list, tuple)) else pw.get("kind", "")
                        if pk and pk not in known_powers:
                            unk_powers[pk] += 1
                    for e in cs.get("enemies", []):
                        for pw in e.get("powers", []):
                            pk = pw[0] if isinstance(pw, (list, tuple)) else pw.get("kind", "")
                            if pk and pk not in known_powers:
                                unk_powers[pk] += 1
                    if (
                        last_combat is None
                        or last_combat.get("encounter") != cs.get("encounter")
                        or (int(cs.get("round", 1)) == 1 and int(last_combat.get("round", 1)) > 1)
                    ):
                        last_combat_start = {
                            "hp": int(cs["player"]["hp"]),
                            "potions": len(cs.get("potions", [])),
                            "max_energy": int(cs.get("max_energy", 3)),
                        }
                    last_combat = cs
                    if not cs.get("actions"):
                        break
                    st = eng.run_step(cp.act(cs))
                    continue

                acts = st.get("actions", [])
                if not acts:
                    break
                for a in acts:
                    if a.get("type") == "ancient_option":
                        rk = a.get("relic_kind", "")
                        if rk:
                            ancient_offered[rk] += 1
                            if rk not in macro_known_relics:
                                unk_relics_macro[rk] += 1
                    elif a.get("type") in ("take_relic", "buy_relic"):
                        rk = a.get("relic_kind") or a.get("kind") or ""
                        if rk and rk not in macro_known_relics:
                            unk_relics_macro[rk] += 1

                a_idx = mp.act(st)
                chosen = acts[a_idx]
                atype = chosen.get("type", "")
                ab = min(2, act)
                if ph == "rest_site" and atype == "rest_option":
                    rest_choices[ab][chosen.get("kind", "?")] += 1
                elif ph == "rewards" and any(x.get("type") == "pick_card" for x in acts):
                    pick_choices[ab]["pick" if atype == "pick_card" else "skip"] += 1
                elif ph == "shop":
                    shop_choices[ab][atype] += 1
                elif atype == "select_card":
                    purpose = str(chosen.get("purpose", "")).lower()
                    ck = (chosen.get("card") or {}).get("kind", "?")
                    if "upgrade" in purpose or "smith" in purpose:
                        smithed_cards[ck] += 1
                    elif "remove" in purpose or "purge" in purpose:
                        removed_cards[ck] += 1
                elif atype == "ancient_option":
                    ancient_picked[chosen.get("relic_kind", "?")] += 1
                elif atype == "take_relic":
                    boss_relics_picked[chosen.get("relic_kind", chosen.get("kind", "?"))] += 1

                st = eng.run_step(a_idx)

    total_rest = sum(sum(c.values()) for c in rest_choices.values())
    total_smith = sum(c.get("SMITH", 0) for c in rest_choices.values())
    total_removes = sum(c.get("remove_card", 0) for c in shop_choices.values())
    total_picks = sum(c.get("pick", 0) for c in pick_choices.values())
    total_skips = sum(c.get("skip", 0) for c in pick_choices.values())

    def _avg_entry(arr: list[dict[str, float]]) -> dict[str, float]:
        if not arr:
            return {"n": 0}
        return {"n": len(arr), **{k: float(np.mean([x[k] for x in arr])) for k in arr[0]}}

    report = {
        "combat_pkg": str(combat_pkg),
        "macro_pkg": str(macro_pkg),
        "n_seeds": n_seeds,
        "funnel": {
            "act1_clear": a1_clears / n_seeds,
            "act2_clear": a2_clears / n_seeds,
            "victory": victories / n_seeds,
            "avg_floor": float(np.mean(floors)),
        },
        "campfire": {
            "total": total_rest,
            "smith": total_smith,
            "smith_rate": total_smith / max(1, total_rest),
            "top_smithed": smithed_cards.most_common(12),
        },
        "deck_discipline": {
            "shop_removes": total_removes,
            "card_pick_rate": total_picks / max(1, total_picks + total_skips),
            "top_removed": removed_cards.most_common(12),
            "act2_entry": _avg_entry(entry_stats[1]),
            "act3_entry": _avg_entry(entry_stats[2]),
            "act3_entry_energy": dict(act3_energies),
        },
        "boss_readiness": {
            "act2_boss_deaths": len(act2_boss_deaths),
            "act2_boss_avg_hp_left_pct": float(np.mean([x["boss_hp_left_pct"] for x in act2_boss_deaths])) if act2_boss_deaths else 0.0,
            "act3_boss_deaths": len(act3_boss_deaths),
            "act3_boss_avg_hp_left_pct": float(np.mean([x["boss_hp_left_pct"] for x in act3_boss_deaths])) if act3_boss_deaths else 0.0,
            "act3_boss_avg_turns": float(np.mean([x["turns"] for x in act3_boss_deaths])) if act3_boss_deaths else 0.0,
            "act3_death_floors": sorted(act3_death_floors.items()),
            "top_deaths_by_act": {f"act_{a+1}": deaths_by_act_enc[a].most_common(6) for a in (0, 1, 2)},
        },
        "vocab_blindspots": {
            "unknown_relics_combat_count": len(unk_relics_combat),
            "unknown_relics_macro_count": len(unk_relics_macro),
            "unknown_relics_macro_top": unk_relics_macro.most_common(60),
            "unknown_powers_top": unk_powers.most_common(20),
            "unknown_cards_top": unk_cards.most_common(20),
            "ancient_offered_all": ancient_offered.most_common(60),
        },
    }

    print(f"=== FORENSIC DIAGNOSIS ({combat_pkg.name} + {macro_pkg.name}, N={n_seeds}) ===")
    f = report["funnel"]
    print(f"  Funnel: A1={f['act1_clear']*100:.0f}% | A2={f['act2_clear']*100:.0f}% | Vic={f['victory']*100:.0f}% | AvgFlr={f['avg_floor']:.2f}")
    print(f"  Campfire: Smith={total_smith}/{total_rest} ({report['campfire']['smith_rate']*100:.1f}%) | Top Smithed={smithed_cards.most_common(6)}")
    print(f"  Deck: ShopRem={total_removes} | Pick={report['deck_discipline']['card_pick_rate']*100:.1f}% | Top Removed={removed_cards.most_common(6)}")
    a3 = report["deck_discipline"]["act3_entry"]
    print(f"  Act3 Entry (n={a3.get('n',0)}): deck={a3.get('deck',0):.1f} upg={a3.get('upg',0):.1f} strikes={a3.get('strikes',0):.2f} defends={a3.get('defends',0):.2f} E={dict(act3_energies)}")
    b = report["boss_readiness"]
    print(f"  Boss Readiness: A2 Boss deaths={b['act2_boss_deaths']} (left={b['act2_boss_avg_hp_left_pct']:.1f}%) | A3 Boss deaths={b['act3_boss_deaths']} (left={b['act3_boss_avg_hp_left_pct']:.1f}%, turns={b['act3_boss_avg_turns']:.1f})")
    vb = report["vocab_blindspots"]
    print(f"  Blindspots: unk_relics(combat={vb['unknown_relics_combat_count']}, macro={vb['unknown_relics_macro_count']}) | unk_powers={len(unk_powers)} | unk_cards={len(unk_cards)}")

    if out_json is not None:
        save_json(report, out_json)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combat-pkg", type=Path, default=ROOT / "experiments" / "stage7d_combat_package")
    ap.add_argument("--macro-pkg", type=Path, default=ROOT / "experiments" / "stage7d_macro_package")
    ap.add_argument("--macro-kind", choices=("7c", "7d", "7e"), default="7d")
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run_forensic_diagnosis(
        combat_pkg=args.combat_pkg,
        macro_pkg=args.macro_pkg,
        macro_kind=args.macro_kind,
        n_seeds=args.n_seeds,
        out_json=args.out,
    )


if __name__ == "__main__":
    main()
