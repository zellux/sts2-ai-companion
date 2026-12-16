"""Cycle 6 (Stage 7F) Locked 100-Seed Full-Run Benchmark & Forensic Verification."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage6.protocol import load_stage6_seeds
from .diagnose import run_forensic_diagnosis
from .eval_7b import eval_3act_run_arm
from .infoset_search import SearchConfig
from .train_7e_macro import Cycle5OnnxMacroPolicy


def run_stage7f_eval(num_workers: int = 16) -> dict[str, Any]:
    out_dir = ROOT / "experiments" / "stage7f_cycle6"
    out_dir.mkdir(parents=True, exist_ok=True)

    s7c_combat = ROOT / "experiments" / "stage7c_combat_package"
    s7d_combat = ROOT / "experiments" / "stage7d_combat_package"
    s7e_combat = ROOT / "experiments" / "stage7e_combat_package"
    s7e_macro = ROOT / "experiments" / "stage7e_macro_package"
    s7f_macro = ROOT / "experiments" / "stage7f_macro_package"

    run_seeds = load_stage6_seeds()["test"]
    print(f"=== Cycle 6 (7F) Full Run Benchmark (N={len(run_seeds)} Blind 3-Act Seeds, workers={num_workers}) ===", flush=True)
    eb_cfg = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}),
    )
    adaptive_cfg = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1,
    )

    fr_arms: list[tuple[str, Path, SearchConfig | None, Any]] = [
        ("Cycle 5 (7E) Full (Pure · 0 Search)", s7e_combat, None, lambda: Cycle5OnnxMacroPolicy(s7e_macro)),
        ("Cycle 6 (7F) Full (Combat v4 + 7F Macro · Pure)", s7e_combat, None, lambda: Cycle5OnnxMacroPolicy(s7f_macro)),
        ("Stage 7D Combat v3 + Cycle 6 Macro (Pure)", s7d_combat, None, lambda: Cycle5OnnxMacroPolicy(s7f_macro)),
        ("Cycle 6 Full + 7B Elite+Boss Search", s7e_combat, eb_cfg, lambda: Cycle5OnnxMacroPolicy(s7f_macro)),
        ("Cycle 6 Full + 7B Act-Adaptive Search", s7e_combat, adaptive_cfg, lambda: Cycle5OnnxMacroPolicy(s7f_macro)),
        ("7C Combat v2 + Cycle 6 Macro + 7B Adaptive", s7c_combat, adaptive_cfg, lambda: Cycle5OnnxMacroPolicy(s7f_macro)),
        ("7D Combat v3 + Cycle 6 Macro + 7B Adaptive", s7d_combat, adaptive_cfg, lambda: Cycle5OnnxMacroPolicy(s7f_macro)),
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
            f"  [{label:47s}] A1={a1:3d}% | A2={a2:3d}% | Vic={v:2d}% "
            f"| Flr={avg_flr:5.2f} | Deck={avg_deck:4.1f} | Rel={avg_rel:4.1f} "
            f"| D={d_act.get(0,0)}/{d_act.get(1,0)}/{d_act.get(2,0)} "
            f"| p95={lat['search_p95_ms'] if scfg else 0.0:4.1f}ms ({elapsed:.1f}s)",
            flush=True,
        )

    a1_7e = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 5 (7E) Full (Pure · 0 Search)"]])
    a1_7f = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 6 (7F) Full (Combat v4 + 7F Macro · Pure)"]])
    a2_7e = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 5 (7E) Full (Pure · 0 Search)"]])
    a2_7f = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 6 (7F) Full (Combat v4 + 7F Macro · Pure)"]])
    a2_7f_s = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Cycle 6 Full + 7B Act-Adaptive Search"]])
    v_7e = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Cycle 5 (7E) Full (Pure · 0 Search)"]])
    v_7f = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Cycle 6 (7F) Full (Combat v4 + 7F Macro · Pure)"]])
    v_7f_s = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Cycle 6 Full + 7B Act-Adaptive Search"]])

    fr_cis = {
        "act1_7f_pure_vs_7e_pure": paired_bootstrap_ci(a1_7f - a1_7e),
        "act2_7f_pure_vs_7e_pure": paired_bootstrap_ci(a2_7f - a2_7e),
        "act2_7f_search_vs_7e_pure": paired_bootstrap_ci(a2_7f_s - a2_7e),
        "vic_7f_pure_vs_7e_pure": paired_bootstrap_ci(v_7f - v_7e),
        "vic_7f_search_vs_7e_pure": paired_bootstrap_ci(v_7f_s - v_7e),
    }

    print("\n=== Cycle 6 Forensic Verification (`diagnose.py`) ===", flush=True)
    diag_7f = run_forensic_diagnosis(
        combat_pkg=s7e_combat,
        macro_pkg=s7f_macro,
        macro_kind="7e",
        n_seeds=100,
        out_path=out_dir / "forensic_7f.json",
    )

    report = {
        "stage": "stage7f-cycle6",
        "full_run": fr_reports,
        "full_run_cis": fr_cis,
        "forensic_7f": diag_7f,
    }
    save_json(report, out_dir / "stage7f_report.json")
    print(f"\nSaved Cycle 6 report to {out_dir / 'stage7f_report.json'}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    run_stage7f_eval(num_workers=args.workers)


if __name__ == "__main__":
    main()
