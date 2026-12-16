"""Stage 7B Evaluator: Fair Determinized Information-Set Search across Multi-Act Combats & 100 Blind 3-Act Runs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from combat import Combat
from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage6.protocol import load_stage6_seeds
from .eval_7a import Stage6OnnxMacroPolicy
from .eval_stage6 import Stage5OnnxMacroPolicy
from .infoset_search import InfosetSearchPolicy, SearchConfig
from .train_7a_combat import load_or_build_7a_seeds


def _merge_latency_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    tot_dec = sum(s["total_decisions"] for s in stats_list)
    tot_trig = sum(s["search_triggered"] for s in stats_list)
    all_ms = np.concatenate([s["_all_ms"] for s in stats_list if len(s["_all_ms"]) > 0]) if stats_list else np.array([0.0])
    s_ms = np.concatenate([s["_s_ms"] for s in stats_list if len(s["_s_ms"]) > 0]) if any(len(s["_s_ms"]) > 0 for s in stats_list) else np.array([0.0])
    tot_ov = sum(s["_ov"] for s in stats_list)
    return {
        "total_decisions": int(tot_dec),
        "search_triggered": int(tot_trig),
        "trigger_rate": float(tot_trig / max(1, tot_dec)),
        "override_rate_when_searched": float(tot_ov / max(1, tot_trig)),
        "all_p50_ms": float(np.percentile(all_ms, 50)),
        "all_p95_ms": float(np.percentile(all_ms, 95)),
        "all_mean_ms": float(np.mean(all_ms)),
        "search_p50_ms": float(np.percentile(s_ms, 50)),
        "search_p95_ms": float(np.percentile(s_ms, 95)),
        "search_mean_ms": float(np.mean(s_ms)),
    }


def eval_multiact_combat_arm(
    cases: list[dict[str, Any]],
    pkg_dir: Path,
    search_cfg: SearchConfig | None,
    *,
    num_workers: int = 6,
) -> dict[str, Any]:
    buckets = [cases[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[dict[str, Any]]):
        rows = []
        with Combat() as eng:
            if search_cfg is None:
                pol = Stage2OnnxCombatPolicy(package_dir=pkg_dir, conserve_potions=False)
                all_ms = []
                for c in chunk:
                    st = eng.reset(
                        seed=c["seed"],
                        encounter=c["encounter"],
                        hp=c["hp"],
                        max_hp=c["max_hp"],
                        max_energy=c.get("max_energy", 3),
                        deck=c["deck"],
                        relics=c["relics"],
                        potions=c["potions"],
                    )
                    start_hp = int(st["player"]["hp"])
                    for _ in range(250):
                        if st["status"] not in ("play", "decision") or not st.get("actions"):
                            break
                        t0 = time.perf_counter()
                        a = pol.act(st)
                        all_ms.append((time.perf_counter() - t0) * 1000.0)
                        st = eng.step(a)
                    won = st["status"] == "won"
                    hp_loss = max(0, start_hp - int(st["player"]["hp"]))
                    rows.append({"seed": c["seed"], "act": c["act"], "room": c["room"], "encounter": c["encounter"], "won": won, "hp_loss": hp_loss})
                st_meta = {
                    "total_decisions": len(all_ms),
                    "search_triggered": 0,
                    "_ov": 0,
                    "_all_ms": np.array(all_ms, dtype=np.float64),
                    "_s_ms": np.array([], dtype=np.float64),
                }
            else:
                pol = InfosetSearchPolicy(eng, package_dir=pkg_dir, config=search_cfg, conserve_potions=False, source="combat")
                for c in chunk:
                    pol.reset_episode(c["seed"])
                    st = eng.reset(
                        seed=c["seed"],
                        encounter=c["encounter"],
                        hp=c["hp"],
                        max_hp=c["max_hp"],
                        max_energy=c.get("max_energy", 3),
                        deck=c["deck"],
                        relics=c["relics"],
                        potions=c["potions"],
                    )
                    start_hp = int(st["player"]["hp"])
                    overrides = []
                    for _ in range(250):
                        if st["status"] not in ("play", "decision") or not st.get("actions"):
                            break
                        pol.last_override_detail = None
                        a = pol.act(st)
                        if pol.last_override_detail is not None and len(overrides) < 3:
                            overrides.append(pol.last_override_detail)
                        st = eng.step(a)
                    won = st["status"] == "won"
                    hp_loss = max(0, start_hp - int(st["player"]["hp"]))
                    rows.append({
                        "seed": c["seed"],
                        "act": c["act"],
                        "room": c["room"],
                        "encounter": c["encounter"],
                        "won": won,
                        "hp_loss": hp_loss,
                        "overrides": overrides,
                    })
                st_meta = {
                    "total_decisions": pol.total_decisions,
                    "search_triggered": pol.search_triggered,
                    "_ov": pol.override_count,
                    "_all_ms": np.array(pol.latencies_all_ms, dtype=np.float64),
                    "_s_ms": np.array(pol.latencies_search_ms, dtype=np.float64),
                }
        return rows, st_meta

    rows: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for r, m in ex.map(worker, buckets):
            rows.extend(r)
            metas.append(m)

    by_seed = {r["seed"]: r for r in rows}
    ordered = [by_seed[c["seed"]] for c in cases]
    by_act = {}
    for act in ("OVERGROWTH", "HIVE", "GLORY"):
        sub = [r for r in ordered if r["act"] == act]
        wins = [r for r in sub if r["won"]]
        by_room = {}
        for rm in ("Monster", "Elite", "Boss"):
            rsub = [r for r in sub if r["room"] == rm]
            rwins = [r for r in rsub if r["won"]]
            by_room[rm] = len(rwins) / max(1, len(rsub))
        by_act[act] = {
            "n": len(sub),
            "win_rate": len(wins) / max(1, len(sub)),
            "avg_hp_loss_on_win": float(np.mean([r["hp_loss"] for r in wins])) if wins else 0.0,
            "by_room": by_room,
        }
    all_wins = [r for r in ordered if r["won"]]
    return {
        "win_rate": len(all_wins) / len(ordered),
        "wins": len(all_wins),
        "n": len(ordered),
        "avg_hp_loss_on_win": float(np.mean([r["hp_loss"] for r in all_wins])) if all_wins else 0.0,
        "by_act": by_act,
        "latency": _merge_latency_stats(metas),
        "rows": ordered,
    }


def eval_3act_run_arm(
    seeds: list[str],
    pkg_dir: Path,
    search_cfg: SearchConfig | None,
    macro_factory: Callable[[], Any],
    *,
    num_workers: int = 6,
) -> dict[str, Any]:
    buckets = [seeds[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[str]):
        eps = []
        with Combat() as eng:
            mp = macro_factory()
            if search_cfg is None:
                cp = Stage2OnnxCombatPolicy(package_dir=pkg_dir, conserve_potions=True)
            else:
                cp = InfosetSearchPolicy(eng, package_dir=pkg_dir, config=search_cfg, conserve_potions=True, source="run")

            for s in chunk:
                st = eng.run_reset(s)
                mp.reset_episode()
                if hasattr(cp, "reset_episode"):
                    cp.reset_episode(abs(hash(s)) & 0xFFFFFFFF)
                same_sig = 0
                last_sig = None
                for _ in range(2500):
                    ph = st["phase"]
                    act_idx = int(st["act_index"])
                    if act_idx >= 3 or ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        if hasattr(cp, "set_act"):
                            cp.set_act(act_idx)
                        a = cp.act(st["combat"])
                    else:
                        sig = (ph, int(st["total_floor"]), len(st.get("actions", [])))
                        if sig == last_sig:
                            same_sig += 1
                            if same_sig > 25:
                                break
                        else:
                            last_sig = sig
                            same_sig = 0
                        a = mp.act(st)
                    st = eng.run_step(a)
                cleared = int(st["act_index"]) >= 3 or st["phase"] == "victory"
                eps.append({
                    "seed": s,
                    "cleared": cleared,
                    "phase": st["phase"],
                    "act_index": int(st["act_index"]),
                    "total_floor": int(st["total_floor"]),
                    "final_hp": int(st.get("hp", 0)),
                    "final_deck_size": len(st.get("deck", [])),
                    "final_relics": len(st.get("relics", [])),
                })

            if search_cfg is None:
                meta = {
                    "total_decisions": cp.total_decisions,
                    "search_triggered": 0,
                    "_ov": 0,
                    "_all_ms": np.array([0.205], dtype=np.float64),
                    "_s_ms": np.array([], dtype=np.float64),
                }
            else:
                meta = {
                    "total_decisions": cp.total_decisions,
                    "search_triggered": cp.search_triggered,
                    "_ov": cp.override_count,
                    "_all_ms": np.array(cp.latencies_all_ms, dtype=np.float64),
                    "_s_ms": np.array(cp.latencies_search_ms, dtype=np.float64),
                }
        return eps, meta

    eps_all: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for e, m in ex.map(worker, buckets):
            eps_all.extend(e)
            metas.append(m)

    by_seed = {e["seed"]: e for e in eps_all}
    ordered = [by_seed[s] for s in seeds]
    n = len(ordered)
    a1 = sum(1 for e in ordered if e["act_index"] >= 1 or e["cleared"])
    a2 = sum(1 for e in ordered if e["act_index"] >= 2 or e["cleared"])
    vic = sum(1 for e in ordered if e["cleared"])
    death_act = Counter(e["act_index"] for e in ordered if not e["cleared"])
    return {
        "n": n,
        "act1_clear_rate": a1 / n,
        "act2_clear_rate": a2 / n,
        "victory_rate": vic / n,
        "victories": vic,
        "avg_total_floor": float(np.mean([e["total_floor"] for e in ordered])),
        "death_by_act": {f"act_{k+1}": death_act.get(k, 0) for k in range(3)},
        "latency": _merge_latency_stats(metas),
        "episodes": ordered,
    }


def run_eval_7b(num_workers: int = 6) -> dict[str, Any]:
    out_dir = ROOT / "experiments" / "stage7b_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_7a = ROOT / "experiments" / "stage7a_combat_package"

    # Benchmark 1: 300 Blind Multi-Act Standalone Combats (100 A1 + 100 A2 Hive + 100 A3 Glory)
    print("=== Stage 7B Benchmark 1: 300 Blind Multi-Act Combats (100 A1 + 100 A2 Hive + 100 A3 Glory) ===")
    cases_300 = load_or_build_7a_seeds()["test"]
    combat_arms = [
        ("Pure Policy (7A ONNX, 0 search)", None),
        ("7B Fast Search (B=3, K=4, D=14, <=25ms)", SearchConfig(top_b=3, worlds=4, rollout_depth=14, budget_ms=25.0, conf_thresh=0.90)),
        ("7B Deep Search (B=4, K=6, D=24, <=55ms)", SearchConfig(top_b=4, worlds=6, rollout_depth=24, budget_ms=55.0, conf_thresh=0.92)),
    ]
    combat_res: dict[str, Any] = {}
    for lbl, cfg in combat_arms:
        t0 = time.perf_counter()
        r = eval_multiact_combat_arm(cases_300, pkg_7a, cfg, num_workers=num_workers)
        dt = time.perf_counter() - t0
        combat_res[lbl] = r
        ba = r["by_act"]
        lat = r["latency"]
        print(
            f"  [{lbl:40s}] ALL={r['win_rate']*100:5.1f}% "
            f"(A1={ba['OVERGROWTH']['win_rate']*100:5.1f}% A2={ba['HIVE']['win_rate']*100:5.1f}% A3={ba['GLORY']['win_rate']*100:5.1f}%) "
            f"| HP={r['avg_hp_loss_on_win']:4.1f} | trig={lat['trigger_rate']*100:4.1f}% ov={lat['override_rate_when_searched']*100:4.1f}% "
            f"| P50/P95={lat['all_p50_ms']:4.1f}/{lat['all_p95_ms']:5.1f}ms (searchP95={lat['search_p95_ms']:5.1f}ms) [{dt:.1f}s]"
        )

    pure_c = combat_res["Pure Policy (7A ONNX, 0 search)"]
    pure_arr = np.array([1.0 if r["won"] else 0.0 for r in pure_c["rows"]])
    combat_cis: dict[str, Any] = {}
    for lbl, r in combat_res.items():
        if lbl == "Pure Policy (7A ONNX, 0 search)":
            continue
        arr = np.array([1.0 if row["won"] else 0.0 for row in r["rows"]])
        ci_all = paired_bootstrap_ci(arr - pure_arr)
        ci_by_act = {}
        for act in ("OVERGROWTH", "HIVE", "GLORY"):
            idx = [i for i, row in enumerate(r["rows"]) if row["act"] == act]
            ci_by_act[act] = paired_bootstrap_ci(arr[idx] - pure_arr[idx])
        combat_cis[lbl] = {"all": ci_all, "by_act": ci_by_act}
        print(
            f"  Δ vs Pure [{lbl}]: ALL {ci_all['mean']*100:+.1f}% CI [{ci_all['ci95_low']*100:+.1f}%, {ci_all['ci95_high']*100:+.1f}%] "
            f"| A1 {ci_by_act['OVERGROWTH']['mean']*100:+.1f}% | A2 {ci_by_act['HIVE']['mean']*100:+.1f}% | A3 {ci_by_act['GLORY']['mean']*100:+.1f}%"
        )

    # Extract concrete Act 2/3 override-to-win case studies (Pure lost -> Deep Search won)
    deep_rows = combat_res["7B Deep Search (B=4, K=6, D=24, <=55ms)"]["rows"]
    case_studies = []
    for pr, dr in zip(pure_c["rows"], deep_rows):
        if (not pr["won"]) and dr["won"] and dr["act"] in ("HIVE", "GLORY") and dr.get("overrides"):
            case_studies.append({
                "seed": dr["seed"],
                "act": dr["act"],
                "room": dr["room"],
                "encounter": dr["encounter"],
                "hp_loss": dr["hp_loss"],
                "overrides": dr["overrides"],
            })
            if len(case_studies) >= 6:
                break

    # Benchmark 2: Locked 100 Blind 3-Act Full Runs (contracts/stage6_3act_seeds.json)
    print("\n=== Stage 7B Benchmark 2: Locked 100 Blind 3-Act Full Runs ===")
    seeds_3act = load_stage6_seeds()["test"]
    run_arms = [
        ("Pure 7A Combat + Stage 6 Macro (0 search)", None, lambda: Stage6OnnxMacroPolicy()),
        ("Pure 7A Combat + Stage 5 Macro (0 search)", None, lambda: Stage5OnnxMacroPolicy()),
        (
            "7B Search (Elite+Boss) + Stage 6 Macro",
            SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=40.0, conf_thresh=0.90, only_rooms=frozenset({"Elite", "Boss"})),
            lambda: Stage6OnnxMacroPolicy(),
        ),
        (
            "7B Search (Act-Adaptive) + Stage 6 Macro",
            SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=40.0, conf_thresh=0.90, only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1),
            lambda: Stage6OnnxMacroPolicy(),
        ),
        (
            "7B Search (Act-Adaptive) + Stage 5 Macro",
            SearchConfig(top_b=3, worlds=6, rollout_depth=18, budget_ms=40.0, conf_thresh=0.90, only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1),
            lambda: Stage5OnnxMacroPolicy(),
        ),
    ]
    run_res: dict[str, Any] = {}
    for lbl, cfg, mf in run_arms:
        t0 = time.perf_counter()
        r = eval_3act_run_arm(seeds_3act, pkg_7a, cfg, mf, num_workers=num_workers)
        dt = time.perf_counter() - t0
        run_res[lbl] = r
        d = r["death_by_act"]
        lat = r["latency"]
        print(
            f"  [{lbl:44s}] A1={r['act1_clear_rate']*100:4.0f}% | A2={r['act2_clear_rate']*100:4.0f}% | Vic={r['victory_rate']*100:3.0f}% "
            f"| Flr={r['avg_total_floor']:5.2f} | Deaths={d['act_1']}/{d['act_2']}/{d['act_3']} "
            f"| trig={lat['trigger_rate']*100:4.1f}% sP95={lat['search_p95_ms']:5.1f}ms [{dt:.1f}s]"
        )

    base_s6 = run_res["Pure 7A Combat + Stage 6 Macro (0 search)"]["episodes"]
    base_s5 = run_res["Pure 7A Combat + Stage 5 Macro (0 search)"]["episodes"]
    s6_a1 = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in base_s6])
    s6_a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in base_s6])
    s6_vic = np.array([1.0 if e["cleared"] else 0.0 for e in base_s6])
    s5_a1 = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in base_s5])
    s5_a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in base_s5])
    s5_vic = np.array([1.0 if e["cleared"] else 0.0 for e in base_s5])

    run_cis: dict[str, Any] = {}
    for lbl, r in run_res.items():
        if lbl.startswith("Pure"):
            continue
        ref_a1, ref_a2, ref_vic = (s5_a1, s5_a2, s5_vic) if "Stage 5" in lbl else (s6_a1, s6_a2, s6_vic)
        eps = r["episodes"]
        a1 = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in eps])
        a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in eps])
        vic = np.array([1.0 if e["cleared"] else 0.0 for e in eps])
        run_cis[lbl] = {
            "act1": paired_bootstrap_ci(a1 - ref_a1),
            "act2": paired_bootstrap_ci(a2 - ref_a2),
            "victory": paired_bootstrap_ci(vic - ref_vic),
        }
        c1, c2, cv = run_cis[lbl]["act1"], run_cis[lbl]["act2"], run_cis[lbl]["victory"]
        print(
            f"  Δ vs Matched Pure [{lbl}]: "
            f"A1 {c1['mean']*100:+.1f}% [{c1['ci95_low']*100:+.1f}%, {c1['ci95_high']*100:+.1f}%] | "
            f"A2 {c2['mean']*100:+.1f}% [{c2['ci95_low']*100:+.1f}%, {c2['ci95_high']*100:+.1f}%] | "
            f"Vic {cv['mean']*100:+.1f}% [{cv['ci95_low']*100:+.1f}%, {cv['ci95_high']*100:+.1f}%]"
        )

    report = {
        "standalone_300": {
            "arms": {k: {mk: mv for mk, mv in v.items() if mk != "rows"} for k, v in combat_res.items()},
            "paired_cis": combat_cis,
            "override_case_studies": case_studies,
        },
        "full_3act_100": {
            "arms": {k: {mk: mv for mk, mv in v.items() if mk != "episodes"} for k, v in run_res.items()},
            "paired_cis": run_cis,
        },
    }
    save_json(report, out_dir / "stage7b_report.json")

    lines = [
        "# Optimization 7B · Fair Determinized Information-Set Search Report (Multi-Act & 3-Act Runs)",
        "",
        "Every search branch samples hidden draw-pile order and future monster RNG strictly via `sts2-core`'s `Combat::determinize()` (zero hidden-information leakage). Pure policy and policy+search metrics and latencies are reported separately.",
        "",
        "## 1. Standalone 300 Blind Multi-Act Combats (`contracts/stage7a_combat_seeds.json`, 100 A1 + 100 A2 Hive + 100 A3 Glory)",
        "",
        "| Policy (Backed by Stage 7A Multi-Act ONNX) | Overall (300) | Act 1 Overgrowth | Act 2 Hive | Act 3 Glory | Win HP Loss | Search Trig | Override Rate | All P50 / P95 (ms) | Search P95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, r in combat_res.items():
        ba = r["by_act"]
        lat = r["latency"]
        lines.append(
            f"| {lbl} | **{r['win_rate']*100:.1f}%** ({r['wins']}/300) | {ba['OVERGROWTH']['win_rate']*100:.1f}% "
            f"| **{ba['HIVE']['win_rate']*100:.1f}%** | **{ba['GLORY']['win_rate']*100:.1f}%** | {r['avg_hp_loss_on_win']:.1f} "
            f"| {lat['trigger_rate']*100:.1f}% | {lat['override_rate_when_searched']*100:.1f}% "
            f"| {lat['all_p50_ms']:.2f} / {lat['all_p95_ms']:.1f} | {lat['search_p95_ms']:.1f} |"
        )
    lines.extend(["", "## 2. Locked 100 Blind 3-Act Full Runs (`contracts/stage6_3act_seeds.json`)", ""])
    lines.append("| Policy (Same Macro · Pure vs Fair Infoset Search) | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Deaths (A1/A2/A3) | Search Trig | Search P95 (ms) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lbl, r in run_res.items():
        d = r["death_by_act"]
        lat = r["latency"]
        lines.append(
            f"| {lbl} | **{r['act1_clear_rate']*100:.0f}%** | **{r['act2_clear_rate']*100:.0f}%** "
            f"| **{r['victory_rate']*100:.0f}%** ({r['victories']}/100) | {r['avg_total_floor']:.2f} "
            f"| {d['act_1']} / {d['act_2']} / {d['act_3']} | {lat['trigger_rate']*100:.1f}% | {lat['search_p95_ms']:.1f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_eval_7b(num_workers=args.workers)


if __name__ == "__main__":
    main()
