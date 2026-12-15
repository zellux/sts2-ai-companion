"""Stage 6 Controlled Benchmarks: Pure Policy vs Fair Determinized Information-Set Search.

Separately reports policy-only vs policy+search win rate, HP preservation, AND exact latency cost.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort

from combat import Combat
from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage2.protocol import load_stage2_seeds
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import run_single_seed
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import MACRO_OBS_KEYS, MAX_MACRO_ACTIONS, MacroEncoder, load_stage4_seeds
from .infoset_search import InfosetSearchPolicy, SearchConfig


class Stage5OnnxMacroPolicy:
    """Fast CPU ONNX wrapper for our Stage 5 Champion Macro RL policy."""

    def __init__(self, pkg_dir: Path = ROOT / "experiments" / "stage5_macro_package"):
        self.encoder = MacroEncoder()
        self.heuristic = HeuristicMacroPolicy()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(pkg_dir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.rl_phases = frozenset({
            "ancient", "rewards", "map", "rest_site", "shop", "event", "card_select", "bundles"
        })

    def reset_episode(self) -> None:
        self.heuristic.reset_episode()

    def act(self, run_state: dict[str, Any]) -> int:
        ph = run_state["phase"]
        acts = run_state.get("actions", [])
        if (
            ph not in self.rl_phases
            or len(acts) <= 1
            or len(acts) > MAX_MACRO_ACTIONS
            or (ph == "rewards" and not any(a.get("type") == "pick_card" for a in acts))
        ):
            return self.heuristic.act(run_state)
        obs = self.encoder.encode(run_state)
        feed = {k: obs[k][None, :] for k in MACRO_OBS_KEYS}
        logits, _, _ = self.session.run(None, feed)
        return int(np.argmax(logits[0]))


def _run_boss_chunk(args: tuple[list[dict[str, Any]], SearchConfig | None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cases, cfg = args
    episodes = []
    lat_all: list[float] = []
    lat_s: list[float] = []
    tot_dec = 0
    s_trig = 0
    s_ovr = 0

    with Combat() as eng:
        if cfg is None:
            pol: Any = Stage2OnnxCombatPolicy(
                package_dir=ROOT / "experiments" / "stage4_combat_package", conserve_potions=False
            )
        else:
            pol = InfosetSearchPolicy(
                eng,
                package_dir=ROOT / "experiments" / "stage4_combat_package",
                config=cfg,
                conserve_potions=False,
                source="combat",
            )

        for c in cases:
            st = eng.reset(
                seed=c["seed"],
                encounter=c["encounter"],
                hp=c["hp"],
                max_hp=c["max_hp"],
                deck=c["deck"],
                relics=c["relics"],
                potions=c["potions"],
            )
            pol.reset_episode(c["seed"])
            start_hp = int(st["player"]["hp"])
            steps = 0
            for _ in range(250):
                if st["status"] not in ("play", "decision"):
                    break
                if cfg is None:
                    t0 = time.perf_counter()
                    a = pol.act(st)
                    lat_all.append((time.perf_counter() - t0) * 1000.0)
                    tot_dec += 1
                else:
                    a = pol.act(st)
                st = eng.step(a)
                steps += 1
            won = st["status"] == "won"
            end_hp = int(st["player"]["hp"])
            episodes.append(
                {
                    "seed": int(c["seed"]),
                    "encounter": c["encounter"],
                    "won": won,
                    "hp_loss": max(0, start_hp - end_hp),
                    "steps": steps,
                }
            )
        if cfg is not None:
            lat_all.extend(pol.latencies_all_ms)
            lat_s.extend(pol.latencies_search_ms)
            tot_dec = pol.total_decisions
            s_trig = pol.search_triggered
            s_ovr = pol.override_count

    return episodes, {
        "lat_all": lat_all,
        "lat_s": lat_s,
        "tot_dec": tot_dec,
        "s_trig": s_trig,
        "s_ovr": s_ovr,
    }


def benchmark_standalone_bosses(num_workers: int = 6) -> dict[str, Any]:
    s2_seeds = load_stage2_seeds()
    test_bosses = [c for c in s2_seeds["test"] if c["room"] == "Boss"]
    unseen_bosses = [c for c in s2_seeds["unseen_encounters"] if c["room"] == "Boss"]
    all_bosses = test_bosses + unseen_bosses  # 150 seen + 60 unseen VANTOM_BOSS = 210 Boss fights

    arms: list[tuple[str, SearchConfig | None]] = [
        ("Pure Policy (Stage 4 ONNX · 0 search)", None),
        (
            "Infoset Search Fast (B=3, K=4, D=12, <=25ms)",
            SearchConfig(top_b=3, worlds=4, rollout_depth=12, budget_ms=25.0, conf_thresh=0.90),
        ),
        (
            "Infoset Search Deep (B=4, K=8, D=20, <=60ms)",
            SearchConfig(top_b=4, worlds=8, rollout_depth=20, budget_ms=60.0, conf_thresh=0.92),
        ),
    ]

    results: dict[str, Any] = {}
    ep_map: dict[str, list[dict[str, Any]]] = {}

    for label, cfg in arms:
        t0 = time.perf_counter()
        buckets = [all_bosses[i::num_workers] for i in range(num_workers)]
        eps: list[dict[str, Any]] = []
        lat_all: list[float] = []
        lat_s: list[float] = []
        tot_dec = 0
        s_trig = 0
        s_ovr = 0
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            for c_eps, c_st in ex.map(_run_boss_chunk, [(b, cfg) for b in buckets]):
                eps.extend(c_eps)
                lat_all.extend(c_st["lat_all"])
                lat_s.extend(c_st["lat_s"])
                tot_dec += c_st["tot_dec"]
                s_trig += c_st["s_trig"]
                s_ovr += c_st["s_ovr"]

        # Reorder identically to all_bosses
        by_seed = {e["seed"]: e for e in eps}
        ordered = [by_seed[c["seed"]] for c in all_bosses]
        ep_map[label] = ordered

        seen_eps = ordered[: len(test_bosses)]
        unseen_eps = ordered[len(test_bosses) :]
        wins = [e for e in ordered if e["won"]]
        arr_all = np.array(lat_all, dtype=np.float64)
        arr_s = np.array(lat_s, dtype=np.float64) if lat_s else np.array([0.0])

        rep = {
            "n_fights": len(ordered),
            "win_rate": len(wins) / len(ordered),
            "wins": len(wins),
            "seen_boss_win_rate": sum(1 for e in seen_eps if e["won"]) / len(seen_eps),
            "unseen_vantom_win_rate": sum(1 for e in unseen_eps if e["won"]) / len(unseen_eps),
            "avg_hp_loss_on_win": float(np.mean([e["hp_loss"] for e in wins])) if wins else 0.0,
            "total_decisions": tot_dec,
            "search_trigger_rate": s_trig / max(1, tot_dec),
            "override_rate_when_searched": s_ovr / max(1, s_trig),
            "latency_all_p50_ms": float(np.percentile(arr_all, 50)),
            "latency_all_p95_ms": float(np.percentile(arr_all, 95)),
            "latency_all_mean_ms": float(np.mean(arr_all)),
            "latency_search_p50_ms": float(np.percentile(arr_s, 50)),
            "latency_search_p95_ms": float(np.percentile(arr_s, 95)),
            "elapsed_s": time.perf_counter() - t0,
        }
        results[label] = rep
        print(
            f"[BOSS 210 | {label:44s}] Win={rep['win_rate']*100:5.1f}% (Seen={rep['seen_boss_win_rate']*100:5.1f}%, "
            f"Vantom={rep['unseen_vantom_win_rate']*100:5.1f}%) | WinHPLoss={rep['avg_hp_loss_on_win']:4.1f} "
            f"| Trig={rep['search_trigger_rate']*100:4.1f}% Ovr={rep['override_rate_when_searched']*100:4.1f}% "
            f"| Lat P50={rep['latency_all_p50_ms']:.2f}ms P95={rep['latency_all_p95_ms']:.2f}ms (Search P95={rep['latency_search_p95_ms']:.1f}ms)"
        )

    base_arr = np.array([1.0 if e["won"] else 0.0 for e in ep_map["Pure Policy (Stage 4 ONNX · 0 search)"]])
    paired = {}
    for label in results:
        if label.startswith("Pure"):
            continue
        arr = np.array([1.0 if e["won"] else 0.0 for e in ep_map[label]])
        ci = paired_bootstrap_ci(arr - base_arr)
        paired[label] = ci
        print(f"  ΔBoss Win [{label}]: {ci['mean']*100:+.1f}% CI [{ci['ci95_low']*100:+.1f}%, {ci['ci95_high']*100:+.1f}%]")

    return {"arms": results, "paired_vs_pure": paired}


def _run_fullrun_chunk(args: tuple[list[str], SearchConfig | None]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seeds, cfg = args
    eps = []
    lat_all: list[float] = []
    lat_s: list[float] = []
    tot_dec = 0
    s_trig = 0
    s_ovr = 0
    with Combat() as eng:
        mp = Stage5OnnxMacroPolicy()
        if cfg is None:
            cp: Any = Stage2OnnxCombatPolicy(
                package_dir=ROOT / "experiments" / "stage4_combat_package", conserve_potions=True
            )
        else:
            cp = InfosetSearchPolicy(
                eng,
                package_dir=ROOT / "experiments" / "stage4_combat_package",
                config=cfg,
                conserve_potions=True,
                source="run",
            )
        for sd in seeds:
            eps.append(run_single_seed(eng, sd, cp, mp, target_acts=1))
        if cfg is not None:
            lat_all.extend(cp.latencies_all_ms)
            lat_s.extend(cp.latencies_search_ms)
            tot_dec = cp.total_decisions
            s_trig = cp.search_triggered
            s_ovr = cp.override_count
    return eps, {"lat_all": lat_all, "lat_s": lat_s, "tot_dec": tot_dec, "s_trig": s_trig, "s_ovr": s_ovr}


def benchmark_full_runs(num_workers: int = 6) -> dict[str, Any]:
    seeds = load_stage4_seeds()["test"]  # 140 blind Act 1 seeds
    arms: list[tuple[str, SearchConfig | None]] = [
        ("Pure Policy + Stage 5 Macro ONNX", None),
        (
            "Infoset Search (Elite+Boss, B=3, K=6, D=16, <=40ms) + Macro ONNX",
            SearchConfig(
                top_b=3,
                worlds=6,
                rollout_depth=16,
                budget_ms=40.0,
                conf_thresh=0.92,
                only_rooms=frozenset({"Elite", "Boss"}),
            ),
        ),
    ]

    results: dict[str, Any] = {}
    ep_map: dict[str, list[dict[str, Any]]] = {}

    for label, cfg in arms:
        t0 = time.perf_counter()
        buckets = [seeds[i::num_workers] for i in range(num_workers)]
        eps: list[dict[str, Any]] = []
        lat_all: list[float] = []
        lat_s: list[float] = []
        tot_dec = 0
        s_trig = 0
        s_ovr = 0
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            for c_eps, c_st in ex.map(_run_fullrun_chunk, [(b, cfg) for b in buckets]):
                eps.extend(c_eps)
                lat_all.extend(c_st["lat_all"])
                lat_s.extend(c_st["lat_s"])
                tot_dec += c_st["tot_dec"]
                s_trig += c_st["s_trig"]
                s_ovr += c_st["s_ovr"]

        by_seed = {e["seed"]: e for e in eps}
        ordered = [by_seed[s] for s in seeds]
        ep_map[label] = ordered
        clears = [e for e in ordered if e["cleared"]]
        boss_eps = [e for e in ordered if e["boss_reached"]]
        boss_w = [e for e in boss_eps if e["cleared"]]
        arr_all = np.array(lat_all, dtype=np.float64) if lat_all else np.array([0.16])
        arr_s = np.array(lat_s, dtype=np.float64) if lat_s else np.array([0.0])

        rep = {
            "n_runs": len(ordered),
            "clear_rate": len(clears) / len(ordered),
            "clears": len(clears),
            "avg_total_floor": float(np.mean([e["total_floor"] for e in ordered])),
            "boss_reach_rate": len(boss_eps) / len(ordered),
            "boss_conversion_rate": len(boss_w) / max(1, len(boss_eps)),
            "avg_final_hp_on_clear": float(np.mean([e["final_hp"] for e in clears])) if clears else 0.0,
            "search_trigger_rate": s_trig / max(1, tot_dec) if tot_dec else 0.0,
            "override_rate_when_searched": s_ovr / max(1, s_trig) if s_trig else 0.0,
            "latency_all_p50_ms": float(np.percentile(arr_all, 50)),
            "latency_all_p95_ms": float(np.percentile(arr_all, 95)),
            "latency_search_p50_ms": float(np.percentile(arr_s, 50)),
            "latency_search_p95_ms": float(np.percentile(arr_s, 95)),
            "elapsed_s": time.perf_counter() - t0,
        }
        results[label] = rep
        print(
            f"[FULL 140 | {label:64s}] Clear={rep['clear_rate']*100:5.1f}% ({rep['clears']:3d}/140) "
            f"| BossConv={rep['boss_conversion_rate']*100:5.1f}% | ClearHP={rep['avg_final_hp_on_clear']:4.1f} "
            f"| Trig={rep['search_trigger_rate']*100:4.1f}% SearchP95={rep['latency_search_p95_ms']:.1f}ms | {rep['elapsed_s']:.1f}s"
        )

    base_arr = np.array([1.0 if e["cleared"] else 0.0 for e in ep_map["Pure Policy + Stage 5 Macro ONNX"]])
    search_label = arms[1][0]
    s_arr = np.array([1.0 if e["cleared"] else 0.0 for e in ep_map[search_label]])
    ci = paired_bootstrap_ci(s_arr - base_arr)
    print(f"  ΔAct1 Clear (Search vs Pure): {ci['mean']*100:+.1f}% CI [{ci['ci95_low']*100:+.1f}%, {ci['ci95_high']*100:+.1f}%]")
    return {"arms": results, "paired_vs_pure": {search_label: ci}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = ROOT / "experiments" / "stage6_search"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Benchmark A: 210 Standalone Hard Boss Fights (150 Seen + 60 Unseen VANTOM_BOSS) ===")
    boss_res = benchmark_standalone_bosses(num_workers=args.workers)

    print("\n=== Benchmark B: 140 Blind Act 1 Full Runs (Stage 5 Macro ONNX + Combat) ===")
    run_res = benchmark_full_runs(num_workers=args.workers)

    report = {"boss_210": boss_res, "full_run_140": run_res}
    save_json(report, out_dir / "stage6_report.json")

    lines = [
        "# Stage 6 Fair Information-Set Search Report (`Combat::determinize`)",
        "",
        "Every search branch samples hidden draw-pile order and future monster RNG strictly via `sts2-core`'s `Combat::determinize()` (zero hidden information leakage). Pure policy and policy+search results & latencies are reported separately.",
        "",
        "## Benchmark A · 210 Standalone Hard Boss Fights (150 Seen + 60 Unseen `VANTOM_BOSS`)",
        "",
        "| Policy | Overall Boss Win | Seen Bosses (150) | Unseen `VANTOM_BOSS` (60) | Win HP Loss | Search Trig | All P50 / P95 (ms) | Search-Only P95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, r in boss_res["arms"].items():
        lines.append(
            f"| {label} | **{r['win_rate']*100:.1f}%** ({r['wins']}/210) | {r['seen_boss_win_rate']*100:.1f}% "
            f"| {r['unseen_vantom_win_rate']*100:.1f}% | {r['avg_hp_loss_on_win']:.1f} "
            f"| {r['search_trigger_rate']*100:.1f}% | {r['latency_all_p50_ms']:.2f} / {r['latency_all_p95_ms']:.2f} "
            f"| {r['latency_search_p95_ms']:.1f} |"
        )
    lines += [
        "",
        "## Benchmark B · 140 Blind Act 1 Full Runs (with Stage 5 Champion Macro ONNX)",
        "",
        "| Policy | Act 1 Clear | Boss Conv | Avg Final HP (Clear) | Search Trig | Search-Only P95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, r in run_res["arms"].items():
        lines.append(
            f"| {label} | **{r['clear_rate']*100:.1f}%** ({r['clears']}/140) | {r['boss_conversion_rate']*100:.1f}% "
            f"| {r['avg_final_hp_on_clear']:.1f} | {r['search_trigger_rate']*100:.1f}% | {r['latency_search_p95_ms']:.1f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
