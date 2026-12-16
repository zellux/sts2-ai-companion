"""Stage 7D Comprehensive Benchmark & Deck-Discipline Before->After X-Ray.

Evaluates apples-to-apples against Stage 6 / 7A / 7C on BOTH locked suites:
1. Single Combat (`contracts/stage7a_combat_seeds.json`, N=300 fights = 100 A1 + 100 A2 + 100 A3)
   + Act 2/3 Boss breakdown.
2. Full Run (`contracts/stage6_3act_seeds.json`, N=100 blind Floor-1 3-Act runs):
   - Stage 7C Combat v2 + 7C Semantic Macro (Pure)
   - Stage 7D Combat v3 + 7C Semantic Macro (Pure — isolates Boss-focused Combat v3!)
   - Stage 7C Combat v2 + 7D Deck-Discipline Macro (Pure — isolates 7D Macro!)
   - Stage 7D Combat v3 + 7D Deck-Discipline Macro (Pure — full 7D, 0 search!)
   - Stage 7D Full + 7B Elite+Boss Search
   - Stage 7D Full + 7B Act-Adaptive Search
3. Deck-Discipline X-Ray (Before 7C vs After 7D):
   - Campfire Smith vs Heal counts, Shop Remove counts, Card Reward Pick vs Skip %,
     Act 2 / Act 3 entry deck size / upgrades / starter Strikes, and top death encounters!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import time
from typing import Any

import numpy as np

from combat import Combat
from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage6.protocol import load_stage6_seeds
from .eval_7b import eval_3act_run_arm, eval_multiact_combat_arm
from .infoset_search import SearchConfig
from .train_7a_combat import load_or_build_7a_seeds
from .train_7c_macro import Semantic7COnnxMacroPolicy
from .train_7d_macro import DeckQuality7DOnnxMacroPolicy


def _per_boss_rates(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_enc: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "wins": 0})
    for r in rows:
        if r["room"] in ("Boss", "Elite"):
            by_enc[r["encounter"]]["n"] += 1
            if r["won"]:
                by_enc[r["encounter"]]["wins"] += 1
    return {
        k: {"n": v["n"], "wins": v["wins"], "win_rate": v["wins"] / max(1, v["n"])}
        for k, v in sorted(by_enc.items())
    }


def run_deck_xray(
    seeds: list[str],
    combat_pkg: Path,
    macro_factory,
    label: str,
) -> dict[str, Any]:
    cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
    mp = macro_factory()

    rest_by_act = {0: Counter(), 1: Counter(), 2: Counter()}
    pick_by_act = {0: Counter(), 1: Counter(), 2: Counter()}
    shop_by_act = {0: Counter(), 1: Counter(), 2: Counter()}
    deaths_by_act = {0: Counter(), 1: Counter(), 2: Counter()}
    entry_stats: dict[int, list[dict[str, float]]] = {1: [], 2: []}

    with Combat() as eng:
        for sd in seeds:
            mp.reset_episode()
            st = eng.run_reset(sd)
            seen_act = set()
            last_enc = None
            for _ in range(3000):
                ph = st["phase"]
                act = int(st["act_index"])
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
                            "relics": float(len(st.get("relics", []))),
                            "hp": float(st.get("hp", 0)),
                        }
                    )
                if act >= 3 or ph in ("victory", "game_over", "stopped"):
                    if ph == "game_over":
                        deaths_by_act[min(2, act)][last_enc or "NON_COMBAT"] += 1
                    break
                if ph == "combat":
                    cs = st["combat"]
                    last_enc = cs.get("encounter")
                    if not cs.get("actions"):
                        break
                    st = eng.run_step(cp.act(cs))
                    continue
                acts = st.get("actions", [])
                if not acts:
                    break
                a_idx = mp.act(st)
                chosen = acts[a_idx]
                ab = min(2, act)
                if ph == "rest_site" and chosen.get("type") == "rest_option":
                    rest_by_act[ab][chosen.get("kind", "?")] += 1
                elif ph == "rewards" and any(x.get("type") == "pick_card" for x in acts):
                    pick_by_act[ab]["pick" if chosen.get("type") == "pick_card" else "skip"] += 1
                elif ph == "shop":
                    shop_by_act[ab][chosen.get("type", "?")] += 1
                st = eng.run_step(a_idx)

    total_rest = sum(sum(c.values()) for c in rest_by_act.values())
    total_smith = sum(c.get("SMITH", 0) for c in rest_by_act.values())
    total_heal = sum(c.get("HEAL", 0) for c in rest_by_act.values())
    total_removes = sum(c.get("remove_card", 0) for c in shop_by_act.values())
    total_picks = sum(c.get("pick", 0) for c in pick_by_act.values())
    total_skips = sum(c.get("skip", 0) for c in pick_by_act.values())

    def _avg_entry(arr: list[dict[str, float]]) -> dict[str, float]:
        if not arr:
            return {"n": 0}
        out = {"n": len(arr)}
        for k in arr[0]:
            out[k] = float(np.mean([x[k] for x in arr]))
        return out

    return {
        "label": label,
        "total_campfires": total_rest,
        "smith_count": total_smith,
        "heal_count": total_heal,
        "smith_rate": total_smith / max(1, total_rest),
        "shop_remove_count": total_removes,
        "card_pick_rate": total_picks / max(1, total_picks + total_skips),
        "card_skip_rate": total_skips / max(1, total_picks + total_skips),
        "pick_rate_by_act": {
            f"act_{a+1}": pick_by_act[a]["pick"] / max(1, sum(pick_by_act[a].values()))
            for a in (0, 1, 2)
        },
        "act2_entry": _avg_entry(entry_stats[1]),
        "act3_entry": _avg_entry(entry_stats[2]),
        "top_deaths_by_act": {f"act_{a+1}": deaths_by_act[a].most_common(6) for a in (0, 1, 2)},
    }


def run_stage7d_eval(num_workers: int = 6) -> dict[str, Any]:
    out_dir = ROOT / "experiments" / "stage7d_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)

    s7c_combat_pkg = ROOT / "experiments" / "stage7c_combat_package"
    s7d_combat_pkg = ROOT / "experiments" / "stage7d_combat_package"
    s7c_macro_pkg = ROOT / "experiments" / "stage7c_macro_package"
    s7d_macro_pkg = ROOT / "experiments" / "stage7d_macro_package"

    # ==================== 1. SINGLE COMBAT BENCHMARK (300 FIGHTS) ====================
    combat_seeds = load_or_build_7a_seeds()["test"]
    print(f"=== Stage 7D Single Combat Benchmark (N={len(combat_seeds)}) ===")
    fast_cfg = SearchConfig(top_b=3, worlds=4, rollout_depth=14, budget_ms=25.0, conf_thresh=0.90)
    deep_cfg = SearchConfig(top_b=4, worlds=6, rollout_depth=24, budget_ms=55.0, conf_thresh=0.90)

    sc_arms: list[tuple[str, Path, SearchConfig | None]] = [
        ("Stage 7C Combat v2 (Pure)", s7c_combat_pkg, None),
        ("Stage 7D Combat v3 (Boss-Focused · Pure)", s7d_combat_pkg, None),
        ("Stage 7D Combat v3 + 7B Fast Search", s7d_combat_pkg, fast_cfg),
        ("Stage 7D Combat v3 + 7B Deep Search", s7d_combat_pkg, deep_cfg),
    ]
    sc_reports: dict[str, dict[str, Any]] = {}
    sc_rows: dict[str, list[dict[str, Any]]] = {}
    for label, pkg, scfg in sc_arms:
        t0 = time.perf_counter()
        rep = eval_multiact_combat_arm(combat_seeds, pkg, scfg, num_workers=num_workers)
        elapsed = time.perf_counter() - t0
        rows = rep["rows"]
        sc_rows[label] = rows
        clean = {k: v for k, v in rep.items() if k != "rows"}
        clean["by_elite_boss"] = _per_boss_rates(rows)
        clean["elapsed_s"] = elapsed
        sc_reports[label] = clean
        a1 = clean["by_act"]["OVERGROWTH"]["win_rate"] * 100
        a2 = clean["by_act"]["HIVE"]["win_rate"] * 100
        a3 = clean["by_act"]["GLORY"]["win_rate"] * 100
        b23 = [r for r in rows if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
        b23_wr = sum(1 for r in b23 if r["won"]) / max(1, len(b23)) * 100
        clean["act2_3_boss_win_rate"] = b23_wr / 100.0
        print(
            f"  [{label:42s}] ALL={clean['win_rate']*100:5.1f}% ({clean['wins']}/300) "
            f"| A1={a1:5.1f}% A2={a2:5.1f}% A3={a3:5.1f}% | B23={b23_wr:5.1f}% | hpL={clean['avg_hp_loss_on_win']:4.1f} ({elapsed:.1f}s)"
        )

    w7c = np.array([1.0 if r["won"] else 0.0 for r in sc_rows["Stage 7C Combat v2 (Pure)"]])
    w7d = np.array([1.0 if r["won"] else 0.0 for r in sc_rows["Stage 7D Combat v3 (Boss-Focused · Pure)"]])
    w7d_deep = np.array([1.0 if r["won"] else 0.0 for r in sc_rows["Stage 7D Combat v3 + 7B Deep Search"]])
    sc_cis = {
        "7d_pure_vs_7c_pure": paired_bootstrap_ci(w7d - w7c),
        "7d_deep_vs_7c_pure": paired_bootstrap_ci(w7d_deep - w7c),
    }

    # ==================== 2. FULL RUN BENCHMARK (100 BLIND 3-ACT RUNS) ====================
    run_seeds = load_stage6_seeds()["test"]
    print(f"\n=== Stage 7D Full Run Benchmark (N={len(run_seeds)} Blind 3-Act Seeds) ===")
    eb_cfg = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}),
    )
    adaptive_cfg = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1,
    )

    fr_arms: list[tuple[str, Path, SearchConfig | None, Any]] = [
        ("Stage 7C Full (Pure · 0 Search)", s7c_combat_pkg, None, lambda: Semantic7COnnxMacroPolicy(s7c_macro_pkg)),
        ("Stage 7D Combat v3 + 7C Macro (Pure)", s7d_combat_pkg, None, lambda: Semantic7COnnxMacroPolicy(s7c_macro_pkg)),
        ("Stage 7C Combat v2 + 7D Macro (Pure)", s7c_combat_pkg, None, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro_pkg)),
        ("Stage 7D Full (Combat v3 + 7D Macro · Pure)", s7d_combat_pkg, None, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro_pkg)),
        ("Stage 7D Full + 7B Elite+Boss Search", s7d_combat_pkg, eb_cfg, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro_pkg)),
        ("Stage 7D Full + 7B Act-Adaptive Search", s7d_combat_pkg, adaptive_cfg, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro_pkg)),
        ("Stage 7C Combat + 7D Macro + 7B Act-Adaptive", s7c_combat_pkg, adaptive_cfg, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro_pkg)),
    ]

    fr_reports: dict[str, dict[str, Any]] = {}
    fr_eps: dict[str, list[dict[str, Any]]] = {}
    for label, pkg, scfg, mf in fr_arms:
        t0 = time.perf_counter()
        rep = eval_3act_run_arm(run_seeds, pkg, scfg, mf, num_workers=num_workers)
        elapsed = time.perf_counter() - t0
        eps = rep["episodes"]
        fr_eps[label] = eps
        n = len(eps)
        a1 = sum(1 for e in eps if e["act_index"] >= 1 or e["cleared"])
        a2 = sum(1 for e in eps if e["act_index"] >= 2 or e["cleared"])
        v = sum(1 for e in eps if e["cleared"])
        d_act = Counter(e["act_index"] for e in eps if not e["cleared"])
        avg_flr = float(np.mean([e["total_floor"] for e in eps]))
        avg_deck = float(np.mean([e["final_deck_size"] for e in eps]))
        avg_rel = float(np.mean([e["final_relics"] for e in eps]))
        lat = rep["latency"]
        clean = {
            "act1_clear_rate": a1 / n,
            "act2_clear_rate": a2 / n,
            "victory_rate": v / n,
            "victories": v,
            "victory_seeds": [e["seed"] for e in eps if e["cleared"]],
            "avg_total_floor": avg_flr,
            "avg_deck_size": avg_deck,
            "avg_relics": avg_rel,
            "death_by_act": {f"act_{k+1}": d_act.get(k, 0) for k in range(3)},
            "latency": lat,
            "elapsed_s": elapsed,
        }
        fr_reports[label] = clean
        print(
            f"  [{label:46s}] A1={a1:3d}% | A2={a2:3d}% | Vic={v:2d}% "
            f"| Flr={avg_flr:5.2f} | Deck={avg_deck:4.1f} | Rel={avg_rel:4.1f} "
            f"| D={d_act.get(0,0)}/{d_act.get(1,0)}/{d_act.get(2,0)} "
            f"| p95={lat['search_p95_ms'] if scfg else 0.0:4.1f}ms ({elapsed:.1f}s)"
        )

    a2_7c = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7C Full (Pure · 0 Search)"]])
    a2_7d = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7D Full (Combat v3 + 7D Macro · Pure)"]])
    a2_7d_s = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7D Full + 7B Act-Adaptive Search"]])
    v_7c = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7C Full (Pure · 0 Search)"]])
    v_7d = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7D Full (Combat v3 + 7D Macro · Pure)"]])
    v_7d_s = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7D Full + 7B Act-Adaptive Search"]])
    fr_cis = {
        "act2_7d_pure_vs_7c_pure": paired_bootstrap_ci(a2_7d - a2_7c),
        "act2_7d_search_vs_7c_pure": paired_bootstrap_ci(a2_7d_s - a2_7c),
        "vic_7d_pure_vs_7c_pure": paired_bootstrap_ci(v_7d - v_7c),
        "vic_7d_search_vs_7c_pure": paired_bootstrap_ci(v_7d_s - v_7c),
    }

    # ==================== 3. DECK-DISCIPLINE BEFORE -> AFTER X-RAY ====================
    print("\n=== Stage 7D Deck-Discipline X-Ray (7C Pure vs 7D Pure) ===")
    xr_7c = run_deck_xray(run_seeds, s7c_combat_pkg, lambda: Semantic7COnnxMacroPolicy(s7c_macro_pkg), "7C Pure")
    xr_7d = run_deck_xray(run_seeds, s7d_combat_pkg, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro_pkg), "7D Pure")
    for x in (xr_7c, xr_7d):
        a3 = x["act3_entry"]
        print(
            f"  [{x['label']:8s}] Smith={x['smith_count']}/{x['total_campfires']} ({x['smith_rate']*100:4.1f}%) "
            f"| ShopRemove={x['shop_remove_count']} | CardPick={x['card_pick_rate']*100:4.1f}% "
            f"| Act3 Entry (n={a3.get('n',0)}): deck={a3.get('deck',0):.1f}, upg={a3.get('upg',0):.1f}, strikes={a3.get('strikes',0):.2f}"
        )

    report = {
        "single_combat": sc_reports,
        "single_combat_cis": sc_cis,
        "full_run": fr_reports,
        "full_run_cis": fr_cis,
        "deck_xray": {"stage7c_pure": xr_7c, "stage7d_pure": xr_7d},
    }
    save_json(report, out_dir / "stage7d_report.json")

    lines = [
        "# Stage 7D: Late-Game Scaling, Deck Discipline & Act 2/3 Boss Mastery",
        "",
        "## 1. Single Combat Benchmark (`contracts/stage7a_combat_seeds.json`, N = 300 Fights)",
        "",
        "| Policy | Overall | Act 1 | Act 2 Hive | Act 3 Glory | Act 2/3 Bosses | Win HP Loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, r in sc_reports.items():
        lines.append(
            f"| {lbl} | **{r['win_rate']*100:.1f}%** ({r['wins']}/300) "
            f"| {r['by_act']['OVERGROWTH']['win_rate']*100:.1f}% "
            f"| {r['by_act']['HIVE']['win_rate']*100:.1f}% "
            f"| {r['by_act']['GLORY']['win_rate']*100:.1f}% "
            f"| **{r['act2_3_boss_win_rate']*100:.1f}%** "
            f"| {r['avg_hp_loss_on_win']:.1f} |"
        )
    lines += [
        "",
        "## 2. Full Run Benchmark (`contracts/stage6_3act_seeds.json`, N = 100 Blind 3-Act Seeds)",
        "",
        "| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Avg Deck | Avg Relics | Deaths (A1/A2/A3) | Search P95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, r in fr_reports.items():
        d = r["death_by_act"]
        lat = r["latency"]
        p95 = f"{lat['search_p95_ms']:.1f} ms" if lat["search_triggered"] > 0 else "0.0 ms"
        lines.append(
            f"| {lbl} | {r['act1_clear_rate']*100:.0f}% | **{r['act2_clear_rate']*100:.0f}%** "
            f"| **{r['victory_rate']*100:.0f}%** ({r['victories']}/100) | {r['avg_total_floor']:.2f} "
            f"| {r['avg_deck_size']:.1f} | {r['avg_relics']:.1f} | {d['act_1']}/{d['act_2']}/{d['act_3']} | {p95} |"
        )
    lines += [
        "",
        "## 3. Deck-Discipline X-Ray (Before 7C Pure vs After 7D Pure, N = 100 Blind Runs)",
        "",
        "| Metric | Stage 7C Pure | Stage 7D Pure |",
        "| --- | ---: | ---: |",
        f"| Campfire Smith Rate | {xr_7c['smith_count']}/{xr_7c['total_campfires']} ({xr_7c['smith_rate']*100:.1f}%) | **{xr_7d['smith_count']}/{xr_7d['total_campfires']} ({xr_7d['smith_rate']*100:.1f}%)** |",
        f"| Shop Card Removals (100 runs) | {xr_7c['shop_remove_count']} | **{xr_7d['shop_remove_count']}** |",
        f"| Card Reward Pick Rate | {xr_7c['card_pick_rate']*100:.1f}% | **{xr_7d['card_pick_rate']*100:.1f}%** |",
        f"| Act 3 Entry Avg Deck / Upgrades / Strikes | {xr_7c['act3_entry'].get('deck',0):.1f} / {xr_7c['act3_entry'].get('upg',0):.1f} / {xr_7c['act3_entry'].get('strikes',0):.2f} | **{xr_7d['act3_entry'].get('deck',0):.1f} / {xr_7d['act3_entry'].get('upg',0):.1f} / {xr_7d['act3_entry'].get('strikes',0):.2f}** |",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 7D report to {out_dir / 'summary.md'}")
    return report


if __name__ == "__main__":
    run_stage7d_eval()
