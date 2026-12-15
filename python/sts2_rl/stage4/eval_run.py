"""Stage 4 Full-Run Act 1 Evaluator & Cross-Combat Bridge Ablations (same 140 blind seeds)."""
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
from .combat_policies import (
    HeuristicCombatPolicy,
    RandomCombatPolicy,
    Stage2OnnxCombatPolicy,
    Stage2TorchCombatPolicy,
)
from .macro_heuristic import HeuristicMacroPolicy
from .protocol import load_stage4_seeds


def run_single_seed(
    engine: Combat,
    seed: str,
    combat_policy: Any,
    macro_policy: Any,
    *,
    character: str = "Ironclad",
    ascension: int = 0,
    act1: str = "Overgrowth",
    target_acts: int = 1,
    max_total_steps: int = 2500,
    record_log: bool = False,
) -> dict[str, Any]:
    """Play one complete run up to `target_acts` cleared (Act 1 clear = act_index >= 1)."""
    st = engine.run_reset(seed, character=character, ascension=ascension, act1=act1)
    act1_boss_id = st.get("boss_id", "")
    if hasattr(combat_policy, "reset_episode"):
        combat_policy.reset_episode(abs(hash(seed)) & 0xFFFFFFFF)
    if hasattr(macro_policy, "reset_episode"):
        macro_policy.reset_episode()

    combats_fought = 0
    elites_fought = 0
    boss_reached = False
    hp_entering_boss: int | None = None
    potions_entering_boss: int | None = None
    in_combat = False
    combat_decisions = 0
    macro_decisions = 0
    potions_used_monster = 0
    potions_used_elite_boss = 0
    truncated = False
    stopped = False
    trace: list[dict[str, Any]] = []

    same_phase_streak = 0
    last_snap_sig = None

    for _ in range(max_total_steps):
        ph = st["phase"]
        act_idx = int(st["act_index"])
        if act_idx >= target_acts or ph == "victory":
            break
        if ph == "game_over":
            break
        if ph == "stopped":
            stopped = True
            break

        if ph == "combat":
            cstate = st["combat"]
            room = cstate.get("room", "")
            if not in_combat:
                in_combat = True
                combats_fought += 1
                if room == "Elite":
                    elites_fought += 1
                elif room == "Boss":
                    boss_reached = True
                    if hp_entering_boss is None:
                        hp_entering_boss = int(cstate["player"]["hp"])
                        potions_entering_boss = len(cstate.get("potions", []))
                if record_log:
                    trace.append({
                        "floor": int(st["total_floor"]),
                        "phase": "combat_start",
                        "room": room,
                        "encounter": cstate.get("encounter", ""),
                        "hp": int(cstate["player"]["hp"]),
                        "max_hp": int(cstate["player"]["max_hp"]),
                        "potions": [p["kind"] for p in cstate.get("potions", [])],
                        "deck_size": len(st.get("deck", [])),
                    })
            if not cstate.get("actions"):
                stopped = True
                break
            act_i = combat_policy.act(cstate)
            chosen = cstate["actions"][act_i]
            if chosen.get("type") == "potion":
                if room == "Monster":
                    potions_used_monster += 1
                else:
                    potions_used_elite_boss += 1
            combat_decisions += 1
            st = engine.run_step(act_i)
        else:
            in_combat = False
            acts = st.get("actions", [])
            if not acts:
                stopped = True
                break
            sig = (ph, st["act_floor"], st["hp"], st["gold"], len(st["deck"]), len(acts))
            if sig == last_snap_sig:
                same_phase_streak += 1
            else:
                same_phase_streak = 0
                last_snap_sig = sig

            if same_phase_streak >= 12:
                act_i = next(
                    (i for i, a in enumerate(acts) if a["type"] in ("proceed", "skip_reward", "confirm_select")),
                    0,
                )
            else:
                act_i = macro_policy.act(st)
            if record_log:
                trace.append({
                    "floor": int(st["total_floor"]),
                    "phase": ph,
                    "hp": int(st["hp"]),
                    "max_hp": int(st["max_hp"]),
                    "gold": int(st["gold"]),
                    "deck_size": len(st.get("deck", [])),
                    "action": acts[act_i],
                })
            macro_decisions += 1
            st = engine.run_step(act_i)
    else:
        truncated = True

    cleared = int(st["act_index"]) >= target_acts or st["phase"] == "victory"
    res = {
        "seed": seed,
        "cleared": bool(cleared),
        "phase": st["phase"],
        "act_index": int(st["act_index"]),
        "act_floor": int(st["act_floor"]),
        "total_floor": int(st["total_floor"]),
        "final_hp": int(st["hp"]),
        "max_hp": int(st["max_hp"]),
        "final_gold": int(st["gold"]),
        "final_deck_size": len(st.get("deck", [])),
        "final_relics": len(st.get("relics", [])),
        "boss_id": act1_boss_id,
        "combats_fought": combats_fought,
        "elites_fought": elites_fought,
        "boss_reached": boss_reached,
        "hp_entering_boss": hp_entering_boss,
        "potions_entering_boss": potions_entering_boss,
        "potions_used_monster": potions_used_monster,
        "potions_used_elite_boss": potions_used_elite_boss,
        "combat_decisions": combat_decisions,
        "macro_decisions": macro_decisions,
        "truncated": truncated,
        "stopped": stopped,
    }
    if record_log:
        res["trace"] = trace
    return res


def evaluate_run_policy(
    seeds: list[str],
    combat_factory: Callable[[], Any],
    macro_factory: Callable[[], Any],
    *,
    name: str,
    character: str = "Ironclad",
    ascension: int = 0,
    act1: str = "Overgrowth",
    target_acts: int = 1,
    num_workers: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    buckets: list[list[str]] = [[] for _ in range(num_workers)]
    for i, s in enumerate(seeds):
        buckets[i % num_workers].append(s)

    def worker(seed_chunk: list[str]) -> list[dict[str, Any]]:
        if not seed_chunk:
            return []
        cp = combat_factory()
        mp = macro_factory()
        out = []
        with Combat() as eng:
            for sd in seed_chunk:
                out.append(
                    run_single_seed(
                        eng,
                        sd,
                        cp,
                        mp,
                        character=character,
                        ascension=ascension,
                        act1=act1,
                        target_acts=target_acts,
                    )
                )
        return out

    results_by_seed: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for chunk_res in ex.map(worker, buckets):
            for r in chunk_res:
                results_by_seed[r["seed"]] = r

    episodes = [results_by_seed[s] for s in seeds]
    elapsed = time.perf_counter() - t0
    n = len(episodes)
    clears = [r for r in episodes if r["cleared"]]
    boss_eps = [r for r in episodes if r["boss_reached"]]
    boss_wins = [r for r in boss_eps if r["cleared"]]

    by_boss: dict[str, dict[str, Any]] = {}
    for bid in sorted({r["boss_id"] for r in episodes}):
        sub = [r for r in episodes if r["boss_id"] == bid]
        sub_b = [r for r in sub if r["boss_reached"]]
        sub_w = [r for r in sub if r["cleared"]]
        by_boss[bid] = {
            "n_runs": len(sub),
            "boss_reached": len(sub_b),
            "clears": len(sub_w),
            "clear_rate": len(sub_w) / max(1, len(sub)),
            "boss_conversion_rate": len(sub_w) / max(1, len(sub_b)) if sub_b else 0.0,
        }

    return {
        "name": name,
        "n_runs": n,
        "target_acts": target_acts,
        "character": character,
        "ascension": ascension,
        "clear_rate": len(clears) / max(1, n),
        "clears": len(clears),
        "avg_total_floor": float(np.mean([r["total_floor"] for r in episodes])),
        "boss_reach_rate": len(boss_eps) / max(1, n),
        "boss_conversion_rate": len(boss_wins) / max(1, len(boss_eps)) if boss_eps else 0.0,
        "avg_hp_entering_boss": float(np.mean([r["hp_entering_boss"] for r in boss_eps if r["hp_entering_boss"] is not None])) if boss_eps else 0.0,
        "avg_potions_entering_boss": float(np.mean([r["potions_entering_boss"] for r in boss_eps if r["potions_entering_boss"] is not None])) if boss_eps else 0.0,
        "avg_potions_used_monster": float(np.mean([r["potions_used_monster"] for r in episodes])),
        "avg_potions_used_elite_boss": float(np.mean([r["potions_used_elite_boss"] for r in episodes])),
        "avg_final_hp_on_clear": float(np.mean([r["final_hp"] for r in clears])) if clears else 0.0,
        "avg_deck_size": float(np.mean([r["final_deck_size"] for r in episodes])),
        "avg_relics": float(np.mean([r["final_relics"] for r in episodes])),
        "avg_elites": float(np.mean([r["elites_fought"] for r in episodes])),
        "avg_combat_decisions": float(np.mean([r["combat_decisions"] for r in episodes])),
        "avg_macro_decisions": float(np.mean([r["macro_decisions"] for r in episodes])),
        "truncation_rate": sum(1 for r in episodes if r["truncated"]) / max(1, n),
        "stopped_rate": sum(1 for r in episodes if r["stopped"]) / max(1, n),
        "by_boss": by_boss,
        "elapsed_s": elapsed,
        "episodes": episodes,
    }


def run_stage4_benchmark(split: str = "test", num_workers: int = 6) -> dict[str, Any]:
    seeds_doc = load_stage4_seeds()
    seeds = seeds_doc[split]
    out_dir = ROOT / "experiments" / "stage4_fullrun"
    out_dir.mkdir(parents=True, exist_ok=True)

    hp_ckpt = ROOT / "experiments" / "stage2_ppo_hp_penalty" / "seed_2" / "best.pt"
    configs: list[tuple[str, Callable[[], Any], Callable[[], Any]]] = [
        ("Random Combat", lambda: RandomCombatPolicy(0), lambda: HeuristicMacroPolicy()),
        ("Stage2 Heuristic Combat", lambda: HeuristicCombatPolicy(), lambda: HeuristicMacroPolicy()),
        ("Stage2 PPO sparse (ONNX)", lambda: Stage2OnnxCombatPolicy(conserve_potions=False), lambda: HeuristicMacroPolicy()),
        ("Stage2 PPO sparse + Potion Conservation", lambda: Stage2OnnxCombatPolicy(conserve_potions=True), lambda: HeuristicMacroPolicy()),
    ]
    if hp_ckpt.exists():
        configs.append(("Stage2 PPO hp_penalty (s2)", lambda: Stage2TorchCombatPolicy(hp_ckpt, conserve_potions=False), lambda: HeuristicMacroPolicy()))
        configs.append(("Stage2 PPO hp_penalty (s2) + Potion Conservation", lambda: Stage2TorchCombatPolicy(hp_ckpt, conserve_potions=True), lambda: HeuristicMacroPolicy()))

    reports = {}
    for label, cf, mf in configs:
        rep = evaluate_run_policy(seeds, cf, mf, name=label, target_acts=1, num_workers=num_workers)
        reports[label] = rep
        print(
            f"[{label:48s}] Clear={rep['clear_rate']*100:5.1f}% ({rep['clears']:3d}/{rep['n_runs']}) "
            f"| Flr={rep['avg_total_floor']:5.2f} | BossR={rep['boss_reach_rate']*100:5.1f}% "
            f"| BossC={rep['boss_conversion_rate']*100:5.1f}% | BossHP={rep['avg_hp_entering_boss']:4.1f} "
            f"| BossPot={rep['avg_potions_entering_boss']:.2f} | {rep['elapsed_s']:.1f}s"
        )

    best_name = max(reports.keys(), key=lambda k: reports[k]["clear_rate"])
    best_arr = np.array([1.0 if r["cleared"] else 0.0 for r in reports[best_name]["episodes"]])
    heur_arr = np.array([1.0 if r["cleared"] else 0.0 for r in reports["Stage2 Heuristic Combat"]["episodes"]])
    sparse_arr = np.array([1.0 if r["cleared"] else 0.0 for r in reports["Stage2 PPO sparse (ONNX)"]["episodes"]])

    vs_heur = paired_bootstrap_ci(best_arr - heur_arr)
    vs_sparse = paired_bootstrap_ci(best_arr - sparse_arr)

    # Record one representative clear trace for Wiki walkthrough
    sample_clear_seed = next(
        (r["seed"] for r in reports[best_name]["episodes"] if r["cleared"] and r["elites_fought"] >= 1),
        seeds[0],
    )
    best_cf = dict((k, cf) for k, cf, _ in configs)[best_name]
    with Combat() as eng:
        sample_trace = run_single_seed(eng, sample_clear_seed, best_cf(), HeuristicMacroPolicy(), record_log=True)

    compact = {
        "split": split,
        "n_seeds": len(seeds),
        "macro_policy": "HeuristicMacroPolicy (identical across all arms)",
        "best_combat_policy": best_name,
        "policies": {
            k: {mk: mv for mk, mv in v.items() if mk != "episodes"}
            for k, v in reports.items()
        },
        "paired_best_vs_heuristic": vs_heur,
        "paired_best_vs_naive_sparse": vs_sparse,
        "sample_clear_seed": sample_clear_seed,
    }
    save_json(compact, out_dir / f"stage4_{split}.json")
    save_json(sample_trace, out_dir / f"sample_run_{sample_clear_seed}.json")

    lines = [
        f"# Stage 4 Full-Run Act 1 Benchmark ({split}, N={len(seeds)} seeds, Ironclad A0)",
        "",
        "All arms share the exact same deterministic `HeuristicMacroPolicy` and identical seed list (`contracts/stage4_seeds.json`).",
        "",
        "| Combat Policy | Act 1 Clear | Avg Floor | Boss Reach | Boss Conv | HP @ Boss | Potions @ Boss | Potions (Mon / E+B) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, rep in reports.items():
        lines.append(
            f"| {label} | **{rep['clear_rate']*100:.1f}%** ({rep['clears']}/{rep['n_runs']}) "
            f"| {rep['avg_total_floor']:.2f} | {rep['boss_reach_rate']*100:.1f}% "
            f"| {rep['boss_conversion_rate']*100:.1f}% | {rep['avg_hp_entering_boss']:.1f} "
            f"| {rep['avg_potions_entering_boss']:.2f} "
            f"| {rep['avg_potions_used_monster']:.2f} / {rep['avg_potions_used_elite_boss']:.2f} |"
        )
    lines += [
        "",
        f"- **Best vs Stage2 Heuristic**: `{vs_heur['mean']*100:+.1f}%` (95% CI `[{vs_heur['ci95_low']*100:+.1f}%, {vs_heur['ci95_high']*100:+.1f}%]`)",
        f"- **Best vs Naive Stage2 Sparse**: `{vs_sparse['mean']*100:+.1f}%` (95% CI `[{vs_sparse['ci95_low']*100:+.1f}%, {vs_sparse['ci95_high']*100:+.1f}%]`)",
        f"- **Sample Clear Trace**: `{sample_clear_seed}` (Boss `{sample_trace['boss_id']}`, cleared at `{sample_trace['final_hp']}/{sample_trace['max_hp']}` HP, `{sample_trace['elites_fought']}` elites, `{sample_trace['final_relics']}` relics, `{sample_trace['final_deck_size']}` cards)",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nBest: {best_name}")
    print(f"Paired ΔClear vs Heuristic:    {vs_heur['mean']*100:+.1f}% CI [{vs_heur['ci95_low']*100:+.1f}%, {vs_heur['ci95_high']*100:+.1f}%]")
    print(f"Paired ΔClear vs Naive Sparse: {vs_sparse['mean']*100:+.1f}% CI [{vs_sparse['ci95_low']*100:+.1f}%, {vs_sparse['ci95_high']*100:+.1f}%]")
    return compact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_stage4_benchmark(split=args.split, num_workers=args.workers)


if __name__ == "__main__":
    main()
