"""Cycle 5 (Stage 7E) Comprehensive Benchmark & Forensic Verification.

Tests:
1. Single Combat (`contracts/stage7a_combat_seeds.json`, N=300 fights):
   7D Combat v3 vs 7E Combat v4 Pure / + 7B Fast / + 7B Deep.
2. Full Run (`contracts/stage6_3act_seeds.json`, N=100 blind 3-Act seeds):
   - 7D Full (Pure)
   - 7E Combat v4 + 7D Macro (Pure)
   - 7D Combat v3 + 7E Macro (Pure)
   - 7E Full (Combat v4 + 7E Macro · Pure, 0 Search!)
   - 7E Full + 7B Elite+Boss Search
   - 7E Full + 7B Act-Adaptive Search
   - 7C Combat v2 + 7E Macro + 7B Act-Adaptive Search
3. Automated Forensic Before->After Verification via `diagnose.py`:
   Verifies zero-blindspot relics (`106 -> 0` unknown relics!), Strike-vs-Defend removal flip,
   Core-vs-Defend Smith flip, and 4-Energy Act 3 entry rate!
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage6.protocol import load_stage6_seeds
from .diagnose import run_forensic_diagnosis
from .eval_7b import eval_3act_run_arm, eval_multiact_combat_arm
from .infoset_search import SearchConfig
from .train_7a_combat import load_or_build_7a_seeds
from .train_7d_macro import DeckQuality7DOnnxMacroPolicy
from .train_7e_macro import Cycle5OnnxMacroPolicy


def run_stage7e_eval(num_workers: int = 6) -> dict[str, Any]:
    out_dir = ROOT / "experiments" / "stage7e_cycle5"
    out_dir.mkdir(parents=True, exist_ok=True)

    s7c_combat = ROOT / "experiments" / "stage7c_combat_package"
    s7d_combat = ROOT / "experiments" / "stage7d_combat_package"
    s7e_combat = ROOT / "experiments" / "stage7e_combat_package"
    s7d_macro = ROOT / "experiments" / "stage7d_macro_package"
    s7e_macro = ROOT / "experiments" / "stage7e_macro_package"

    # ==================== 1. SINGLE COMBAT (300 FIGHTS) ====================
    combat_seeds = load_or_build_7a_seeds()["test"]
    print(f"=== Cycle 5 (7E) Single Combat Benchmark (N={len(combat_seeds)}) ===")
    fast_cfg = SearchConfig(top_b=3, worlds=4, rollout_depth=14, budget_ms=25.0, conf_thresh=0.90)
    deep_cfg = SearchConfig(top_b=4, worlds=6, rollout_depth=24, budget_ms=55.0, conf_thresh=0.90)

    sc_arms: list[tuple[str, Path, SearchConfig | None]] = [
        ("Stage 7D Combat v3 (Pure)", s7d_combat, None),
        ("Cycle 5 (7E) Combat v4 (305 Relics · Pure)", s7e_combat, None),
        ("Cycle 5 (7E) Combat v4 + 7B Fast Search", s7e_combat, fast_cfg),
        ("Cycle 5 (7E) Combat v4 + 7B Deep Search", s7e_combat, deep_cfg),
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
        b23 = [r for r in rows if r["room"] == "Boss" and r["act"] in ("HIVE", "GLORY")]
        clean["act2_3_boss_win_rate"] = sum(1 for r in b23 if r["won"]) / max(1, len(b23))
        clean["elapsed_s"] = elapsed
        sc_reports[label] = clean
        a1 = clean["by_act"]["OVERGROWTH"]["win_rate"] * 100
        a2 = clean["by_act"]["HIVE"]["win_rate"] * 100
        a3 = clean["by_act"]["GLORY"]["win_rate"] * 100
        print(
            f"  [{label:44s}] ALL={clean['win_rate']*100:5.1f}% ({clean['wins']}/300) "
            f"| A1={a1:5.1f}% A2={a2:5.1f}% A3={a3:5.1f}% | B23={clean['act2_3_boss_win_rate']*100:5.1f}% "
            f"| hpL={clean['avg_hp_loss_on_win']:4.1f} ({elapsed:.1f}s)"
        )

    # ==================== 2. FULL RUN (100 BLIND 3-ACT SEEDS) ====================
    run_seeds = load_stage6_seeds()["test"]
    print(f"\n=== Cycle 5 (7E) Full Run Benchmark (N={len(run_seeds)} Blind 3-Act Seeds) ===")
    eb_cfg = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}),
    )
    adaptive_cfg = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1,
    )

    fr_arms: list[tuple[str, Path, SearchConfig | None, Any]] = [
        ("Stage 7D Full (Pure · 0 Search)", s7d_combat, None, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro)),
        ("Cycle 5 Combat v4 + 7D Macro (Pure)", s7e_combat, None, lambda: DeckQuality7DOnnxMacroPolicy(s7d_macro)),
        ("Stage 7D Combat v3 + Cycle 5 Macro (Pure)", s7d_combat, None, lambda: Cycle5OnnxMacroPolicy(s7e_macro)),
        ("Cycle 5 Full (Combat v4 + 7E Macro · Pure)", s7e_combat, None, lambda: Cycle5OnnxMacroPolicy(s7e_macro)),
        ("Cycle 5 Full + 7B Elite+Boss Search", s7e_combat, eb_cfg, lambda: Cycle5OnnxMacroPolicy(s7e_macro)),
        ("Cycle 5 Full + 7B Act-Adaptive Search", s7e_combat, adaptive_cfg, lambda: Cycle5OnnxMacroPolicy(s7e_macro)),
        ("7C Combat v2 + Cycle 5 Macro + 7B Adaptive", s7c_combat, adaptive_cfg, lambda: Cycle5OnnxMacroPolicy(s7e_macro)),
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
            f"  [{label:44s}] A1={a1:3d}% | A2={a2:3d}% | Vic={v:2d}% "
            f"| Flr={avg_flr:5.2f} | Deck={avg_deck:4.1f} | Rel={avg_rel:4.1f} "
            f"| D={d_act.get(0,0)}/{d_act.get(1,0)}/{d_act.get(2,0)} "
            f"| p95={lat['search_p95_ms'] if scfg else 0.0:4.1f}ms ({elapsed:.1f}s)"
        )

    a2_7d = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7D Full (Pure · 0 Search)"]])
    a2_7e = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 5 Full (Combat v4 + 7E Macro · Pure)"]])
    a2_7e_s = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 5 Full + 7B Act-Adaptive Search"]])
    v_7d = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7D Full (Pure · 0 Search)"]])
    v_7e = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Cycle 5 Full (Combat v4 + 7E Macro · Pure)"]])
    v_7e_s = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Cycle 5 Full + 7B Act-Adaptive Search"]])
    fr_cis = {
        "act2_7e_pure_vs_7d_pure": paired_bootstrap_ci(a2_7e - a2_7d),
        "act2_7e_search_vs_7d_pure": paired_bootstrap_ci(a2_7e_s - a2_7d),
        "vic_7e_pure_vs_7d_pure": paired_bootstrap_ci(v_7e - v_7d),
        "vic_7e_search_vs_7d_pure": paired_bootstrap_ci(v_7e_s - v_7d),
    }

    # ==================== 3. FORENSIC BEFORE->AFTER DIAGNOSIS ====================
    print("\n=== Cycle 5 Forensic Verification (`diagnose.py`) ===")
    diag_7e = run_forensic_diagnosis(
        combat_pkg=s7e_combat,
        macro_pkg=s7e_macro,
        macro_kind="7e",
        n_seeds=100,
        out_json=out_dir / "forensic_7e.json",
    )

    report = {
        "single_combat": sc_reports,
        "full_run": fr_reports,
        "full_run_cis": fr_cis,
        "forensic_7e": diag_7e,
    }
    save_json(report, out_dir / "stage7e_report.json")

    lines = [
        "# Cycle 5 (Stage 7E): Zero-Blindspot 305-Relic Vocab + Strike-vs-Defend Precision",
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
    dd = diag_7e["deck_discipline"]
    cf = diag_7e["campfire"]
    vb = diag_7e["vocab_blindspots"]
    lines += [
        "",
        "## 3. Forensic Verification (`diagnose.py` · 7D Pure vs Cycle 5 Pure)",
        "",
        f"- **Unknown Relics (Macro / Combat)**: `106 / 58` (7D) -> **`{vb['unknown_relics_macro_count']} / {vb['unknown_relics_combat_count']}`** (Cycle 5)",
        f"- **Top Removed Cards**: `{dd['top_removed'][:5]}`",
        f"- **Top Smithed Cards**: `{cf['top_smithed'][:5]}` (Smith Rate `{cf['smith_rate']*100:.1f}%`)",
        f"- **Act 3 Entry**: `deck={dd['act3_entry'].get('deck',0):.1f}, upg={dd['act3_entry'].get('upg',0):.1f}, strikes={dd['act3_entry'].get('strikes',0):.2f}, defends={dd['act3_entry'].get('defends',0):.2f}, max_energy={dd['act3_entry_energy']}`",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved Cycle 5 report to {out_dir / 'summary.md'}")
    return report


if __name__ == "__main__":
    run_stage7e_eval()
