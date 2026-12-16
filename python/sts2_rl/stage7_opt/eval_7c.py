"""Stage 7C Comprehensive Benchmark & `?` Event Behavioral Audit.

Evaluates apples-to-apples against Stage 4 / 6 / 7A / 7B using `eval_7b.py`'s exact runners:
1. Single Combat (`contracts/stage7a_combat_seeds.json`, N=300 fights = 100 A1 + 100 A2 + 100 A3)
   with per-Act and per-Boss breakdowns.
2. Full Run (`contracts/stage6_3act_seeds.json`, N=100 blind Floor-1 3-Act runs):
   - Stage 6 Baseline (S4 Combat + S6 Macro)
   - Stage 7A Combat + S6 Macro (Pure)
   - Stage 7C Combat v2 + S6 Macro (Pure — isolates 103-power/137-card combat vocab upgrade)
   - Stage 7C Combat v2 + 7C Semantic Macro (Pure — isolates `?` event semantic macro upgrade, 0 search!)
   - Stage 7C Full + 7B Act-Adaptive Search (combines 7A + 7B + 7C!)
   - Stage 7C Full + 7B Elite+Boss Search
3. `?` Event Behavioral Audit across the 100 blind seeds (Stage 6 Blind Index vs Stage 7C Semantic Encoder).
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
from ..stage6.eval_3act import load_3act_ckpt
from ..stage6.protocol import load_stage6_seeds
from ..stage6.train_3act import ThreeActRLMacroPolicy
from .eval_7b import eval_3act_run_arm, eval_multiact_combat_arm
from .infoset_search import SearchConfig
from .train_7a_combat import load_or_build_7a_seeds
from .train_7c_macro import Semantic7COnnxMacroPolicy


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


def audit_events_on_seeds(
    seeds: list[str],
    combat_pkg: Path,
    macro_factory,
    label: str,
) -> dict[str, Any]:
    event_choices: dict[str, Counter] = defaultdict(Counter)
    total_events = 0
    leave_choices = 0
    combat_policy = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
    macro_policy = macro_factory()

    with Combat() as eng:
        for sd in seeds:
            macro_policy.reset_episode()
            st = eng.run_reset(sd)
            for _ in range(3000):
                ph = st["phase"]
                if int(st["act_index"]) >= 3 or ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    cs = st["combat"]
                    if not cs.get("actions"):
                        break
                    st = eng.run_step(combat_policy.act(cs))
                    continue
                acts = st.get("actions", [])
                if not acts:
                    break
                act_idx = macro_policy.act(st)
                if ph == "event" and len(acts) > 1:
                    chosen = acts[act_idx]
                    if chosen.get("type") == "event_option":
                        ev_id = str(chosen.get("event_id", "UNKNOWN"))
                        tag = str(chosen.get("tag", ""))
                        tkey = str(chosen.get("text_key", ""))
                        opt_label = f"[{chosen.get('index')}] {tag or tkey}"
                        event_choices[ev_id][opt_label] += 1
                        total_events += 1
                        if any(k in f"{tag} {tkey}".upper() for k in ("LEAVE", "SKIP", "GIVE_UP", "IGNORE", "PROCEED")):
                            leave_choices += 1
                st = eng.run_step(act_idx)

    return {
        "label": label,
        "total_event_decisions": total_events,
        "leave_rate": leave_choices / max(1, total_events),
        "unique_events": len(event_choices),
        "by_event": {ev: dict(cnt.most_common()) for ev, cnt in sorted(event_choices.items())},
    }


def run_stage7c_eval(num_workers: int = 6) -> dict[str, Any]:
    out_dir = ROOT / "experiments" / "stage7c_semantics"
    out_dir.mkdir(parents=True, exist_ok=True)

    s4_pkg = ROOT / "experiments" / "stage4_combat_package"
    s7a_pkg = ROOT / "experiments" / "stage7a_combat_package"
    s7c_combat_pkg = ROOT / "experiments" / "stage7c_combat_package"
    s7c_macro_pkg = ROOT / "experiments" / "stage7c_macro_package"
    s6_macro_ckpt = ROOT / "experiments" / "stage6_3act_ppo" / "seed_1" / "best.pt"
    s6_macro_model, _ = load_3act_ckpt(s6_macro_ckpt)

    # ==================== 1. SINGLE COMBAT BENCHMARK (300 FIGHTS) ====================
    combat_seeds = load_or_build_7a_seeds()["test"]
    print(f"=== Stage 7C Single Combat Benchmark (N={len(combat_seeds)}) ===")

    fast_cfg = SearchConfig(top_b=3, worlds=4, rollout_depth=14, budget_ms=25.0, conf_thresh=0.90)
    deep_cfg = SearchConfig(top_b=4, worlds=6, rollout_depth=24, budget_ms=55.0, conf_thresh=0.90)

    sc_arms: list[tuple[str, Path, SearchConfig | None]] = [
        ("Stage 4 Combat (39 powers · Pure)", s4_pkg, None),
        ("Stage 7A Combat (39 powers · Pure)", s7a_pkg, None),
        ("Stage 7C Combat v2 (103 powers · Pure)", s7c_combat_pkg, None),
        ("Stage 7C Combat v2 + 7B Fast Search", s7c_combat_pkg, fast_cfg),
        ("Stage 7C Combat v2 + 7B Deep Search", s7c_combat_pkg, deep_cfg),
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
        lat = clean["latency"]
        print(
            f"  [{label:38s}] ALL={clean['win_rate']*100:5.1f}% ({clean['wins']}/300) "
            f"| A1={a1:5.1f}% A2={a2:5.1f}% A3={a3:5.1f}% | hpL={clean['avg_hp_loss_on_win']:4.1f} "
            f"| trig={lat['trigger_rate']*100:4.1f}% p95={lat['search_p95_ms'] if scfg else lat['all_p95_ms']:5.1f}ms ({elapsed:.1f}s)"
        )

    w7a = np.array([1.0 if r["won"] else 0.0 for r in sc_rows["Stage 7A Combat (39 powers · Pure)"]])
    w7c = np.array([1.0 if r["won"] else 0.0 for r in sc_rows["Stage 7C Combat v2 (103 powers · Pure)"]])
    w7c_deep = np.array([1.0 if r["won"] else 0.0 for r in sc_rows["Stage 7C Combat v2 + 7B Deep Search"]])
    sc_cis = {
        "7c_pure_vs_7a": paired_bootstrap_ci(w7c - w7a),
        "7c_deep_vs_7a": paired_bootstrap_ci(w7c_deep - w7a),
        "7c_deep_vs_7c_pure": paired_bootstrap_ci(w7c_deep - w7c),
    }
    print(
        f"  Δ Single Combat (7C Pure vs 7A Pure): {sc_cis['7c_pure_vs_7a']['mean']*100:+.1f}% "
        f"CI [{sc_cis['7c_pure_vs_7a']['ci95_low']*100:+.1f}%, {sc_cis['7c_pure_vs_7a']['ci95_high']*100:+.1f}%]"
    )
    print(
        f"  Δ Single Combat (7C+7B Deep vs 7A Pure): {sc_cis['7c_deep_vs_7a']['mean']*100:+.1f}% "
        f"CI [{sc_cis['7c_deep_vs_7a']['ci95_low']*100:+.1f}%, {sc_cis['7c_deep_vs_7a']['ci95_high']*100:+.1f}%]"
    )

    # ==================== 2. FULL RUN BENCHMARK (100 BLIND 3-ACT RUNS) ====================
    run_seeds = load_stage6_seeds()["test"]
    print(f"\n=== Stage 7C Full Run Benchmark (N={len(run_seeds)} Blind 3-Act Seeds) ===")

    adaptive_cfg = SearchConfig(
        top_b=3,
        worlds=4,
        rollout_depth=16,
        budget_ms=40.0,
        conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}),
        search_all_from_act=1,
    )
    eb_cfg = SearchConfig(
        top_b=3,
        worlds=4,
        rollout_depth=16,
        budget_ms=40.0,
        conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}),
    )

    fr_arms: list[tuple[str, Path, SearchConfig | None, Any]] = [
        ("Stage 6 Baseline (S4 Combat + S6 Macro)", s4_pkg, None, lambda: ThreeActRLMacroPolicy(s6_macro_model, greedy=True)),
        ("Stage 7A Combat + S6 Macro (Pure)", s7a_pkg, None, lambda: ThreeActRLMacroPolicy(s6_macro_model, greedy=True)),
        ("Stage 7C Combat v2 + S6 Macro (Pure)", s7c_combat_pkg, None, lambda: ThreeActRLMacroPolicy(s6_macro_model, greedy=True)),
        ("Stage 7C Combat v2 + 7C Semantic Macro (Pure)", s7c_combat_pkg, None, lambda: Semantic7COnnxMacroPolicy(package_dir=s7c_macro_pkg)),
        ("Stage 7C Full + 7B Elite+Boss Search", s7c_combat_pkg, eb_cfg, lambda: Semantic7COnnxMacroPolicy(package_dir=s7c_macro_pkg)),
        ("Stage 7C Full + 7B Act-Adaptive Search", s7c_combat_pkg, adaptive_cfg, lambda: Semantic7COnnxMacroPolicy(package_dir=s7c_macro_pkg)),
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
            f"| trig={lat['trigger_rate']*100:4.1f}% p95={lat['search_p95_ms'] if scfg else 0.0:4.1f}ms ({elapsed:.1f}s)"
        )

    a2_7a = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7A Combat + S6 Macro (Pure)"]])
    a2_7c_pure = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7C Combat v2 + 7C Semantic Macro (Pure)"]])
    a2_7c_search = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in fr_eps["Stage 7C Full + 7B Act-Adaptive Search"]])
    v_7a = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7A Combat + S6 Macro (Pure)"]])
    v_7c_pure = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7C Combat v2 + 7C Semantic Macro (Pure)"]])
    v_7c_search = np.array([1.0 if e["cleared"] else 0.0 for e in fr_eps["Stage 7C Full + 7B Act-Adaptive Search"]])
    fr_cis = {
        "act2_7c_pure_vs_7a_pure": paired_bootstrap_ci(a2_7c_pure - a2_7a),
        "act2_7c_search_vs_7a_pure": paired_bootstrap_ci(a2_7c_search - a2_7a),
        "vic_7c_pure_vs_7a_pure": paired_bootstrap_ci(v_7c_pure - v_7a),
        "vic_7c_search_vs_7a_pure": paired_bootstrap_ci(v_7c_search - v_7a),
    }

    # ==================== 3. ? EVENT BEHAVIORAL AUDIT ====================
    print("\n=== Stage 7C `?` Event Behavioral Audit (N=100 Blind Seeds) ===")
    ev_s6 = audit_events_on_seeds(
        run_seeds, s7c_combat_pkg, lambda: ThreeActRLMacroPolicy(s6_macro_model, greedy=True), "Stage 6 Macro (Blind Index)"
    )
    ev_7c = audit_events_on_seeds(
        run_seeds, s7c_combat_pkg, lambda: Semantic7COnnxMacroPolicy(package_dir=s7c_macro_pkg), "Stage 7C Semantic Macro"
    )
    print(f"  S6 Blind Macro:    {ev_s6['total_event_decisions']} decisions across {ev_s6['unique_events']} events (leave={ev_s6['leave_rate']*100:.1f}%)")
    print(f"  7C Semantic Macro: {ev_7c['total_event_decisions']} decisions across {ev_7c['unique_events']} events (leave={ev_7c['leave_rate']*100:.1f}%)")

    event_diffs: list[dict[str, Any]] = []
    common_events = sorted(set(ev_s6["by_event"].keys()) & set(ev_7c["by_event"].keys()))
    for ev in common_events:
        c6 = ev_s6["by_event"][ev]
        c7 = ev_7c["by_event"][ev]
        n6 = sum(c6.values())
        n7 = sum(c7.values())
        if n6 >= 3 and n7 >= 3:
            top6 = next(iter(c6.items()))
            top7 = next(iter(c7.items()))
            event_diffs.append(
                {
                    "event_id": ev,
                    "s6_n": n6,
                    "s6_top": top6[0],
                    "s6_top_pct": top6[1] / n6,
                    "s6_dist": c6,
                    "s7c_n": n7,
                    "s7c_top": top7[0],
                    "s7c_top_pct": top7[1] / n7,
                    "s7c_dist": c7,
                    "changed_top": top6[0] != top7[0],
                }
            )
    event_diffs.sort(key=lambda x: (not x["changed_top"], -(x["s6_n"] + x["s7c_n"])))

    report = {
        "single_combat": sc_reports,
        "single_combat_cis": sc_cis,
        "full_run": fr_reports,
        "full_run_cis": fr_cis,
        "event_audit": {
            "stage6_blind": ev_s6,
            "stage7c_semantic": ev_7c,
            "notable_shifts": event_diffs[:25],
        },
    }
    save_json(report, out_dir / "stage7c_report.json")

    lines = [
        "# Stage 7C: `?` Event Semantics + Act 2/3 Boss & Late-Game Power Vocabulary",
        "",
        "## 1. Single Combat Benchmark (`contracts/stage7a_combat_seeds.json`, N = 300 Fights)",
        "",
        "| Policy | Overall | Act 1 (Overgrowth) | Act 2 (Hive) | Act 3 (Glory) | Win HP Loss | Search P95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, r in sc_reports.items():
        lat = r["latency"]
        p95 = lat["search_p95_ms"] if lat["search_triggered"] > 0 else lat["all_p95_ms"]
        lines.append(
            f"| {lbl} | **{r['win_rate']*100:.1f}%** ({r['wins']}/300) "
            f"| {r['by_act']['OVERGROWTH']['win_rate']*100:.1f}% "
            f"| {r['by_act']['HIVE']['win_rate']*100:.1f}% "
            f"| {r['by_act']['GLORY']['win_rate']*100:.1f}% "
            f"| {r['avg_hp_loss_on_win']:.1f} | {p95:.1f} ms |"
        )
    lines += [
        "",
        f"- Paired Bootstrap Δ (`7C Pure` vs `7A Pure`): `{sc_cis['7c_pure_vs_7a']['mean']*100:+.1f}%` "
        f"CI `[{sc_cis['7c_pure_vs_7a']['ci95_low']*100:+.1f}%, {sc_cis['7c_pure_vs_7a']['ci95_high']*100:+.1f}%]`",
        f"- Paired Bootstrap Δ (`7C + 7B Deep Search` vs `7A Pure`): `{sc_cis['7c_deep_vs_7a']['mean']*100:+.1f}%` "
        f"CI `[{sc_cis['7c_deep_vs_7a']['ci95_low']*100:+.1f}%, {sc_cis['7c_deep_vs_7a']['ci95_high']*100:+.1f}%]`",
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
        f"- Paired Bootstrap Δ Act 2 Clear (`7C Pure` vs `7A Pure`): `{fr_cis['act2_7c_pure_vs_7a_pure']['mean']*100:+.1f}%` "
        f"CI `[{fr_cis['act2_7c_pure_vs_7a_pure']['ci95_low']*100:+.1f}%, {fr_cis['act2_7c_pure_vs_7a_pure']['ci95_high']*100:+.1f}%]`",
        f"- Paired Bootstrap Δ Act 2 Clear (`7C + 7B Act-Adaptive` vs `7A Pure`): `{fr_cis['act2_7c_search_vs_7a_pure']['mean']*100:+.1f}%` "
        f"CI `[{fr_cis['act2_7c_search_vs_7a_pure']['ci95_low']*100:+.1f}%, {fr_cis['act2_7c_search_vs_7a_pure']['ci95_high']*100:+.1f}%]`",
        "",
        "## 3. `?` Event Behavioral Audit (Stage 6 Blind Index vs Stage 7C Semantic Encoder)",
        "",
        "| Event ID | Stage 6 Top Choice | Stage 7C Semantic Top Choice | Shifted? |",
        "| --- | --- | --- | --- |",
    ]
    for d in event_diffs[:15]:
        lines.append(
            f"| `{d['event_id']}` | `{d['s6_top']}` ({d['s6_top_pct']*100:.0f}%, n={d['s6_n']}) "
            f"| `{d['s7c_top']}` ({d['s7c_top_pct']*100:.0f}%, n={d['s7c_n']}) | {'YES' if d['changed_top'] else 'no'} |"
        )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 7C report to {out_dir / 'summary.md'}")
    return report


if __name__ == "__main__":
    run_stage7c_eval()
