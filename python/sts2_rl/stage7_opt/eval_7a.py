"""Stage 7A Evaluator: Standalone Multi-Act Combat (300 fights) + Locked 100-Seed 3-Act Full Runs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from combat import Combat
from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage2.export_onnx import export_stage2_onnx
from ..stage2.protocol import load_stage2_protocol
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage6.protocol import MAX_3ACT_ACTIONS, ThreeActMacroEncoder, load_stage6_seeds
from ..stage6.run_env import FULL_3ACT_PHASES
from .eval_stage6 import Stage5OnnxMacroPolicy
from .train_7a_combat import load_or_build_7a_seeds


class Stage6OnnxMacroPolicy:
    def __init__(self, pkg_dir: Path = ROOT / "experiments" / "stage6_3act_package"):
        self.encoder = ThreeActMacroEncoder()
        self.heuristic = HeuristicMacroPolicy()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(pkg_dir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def reset_episode(self) -> None:
        self.heuristic.reset_episode()

    def act(self, run_state: dict[str, Any]) -> int:
        ph = run_state["phase"]
        acts = run_state.get("actions", [])
        if (
            ph not in FULL_3ACT_PHASES
            or len(acts) <= 1
            or len(acts) > MAX_3ACT_ACTIONS
            or (ph == "rewards" and not any(a.get("type") == "pick_card" for a in acts))
        ):
            return self.heuristic.act(run_state)
        obs = self.encoder.encode(run_state)
        feed = {k: obs[k][None, :] for k in MACRO_OBS_KEYS}
        logits, _, _ = self.session.run(None, feed)
        return int(np.argmax(logits[0]))


def eval_onnx_on_cases(pkg_dir: Path, cases: list[dict[str, Any]], num_workers: int = 6) -> dict[str, Any]:
    buckets = [cases[i::num_workers] for i in range(num_workers)]

    def worker(chunk):
        cp = Stage2OnnxCombatPolicy(package_dir=pkg_dir, conserve_potions=False)
        out = []
        with Combat() as eng:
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
                    st = eng.step(cp.act(st))
                won = st["status"] == "won"
                hp_loss = max(0, start_hp - int(st["player"]["hp"]))
                out.append({"seed": c["seed"], "act": c["act"], "room": c["room"], "won": won, "hp_loss": hp_loss})
        return out

    rows = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(worker, buckets):
            rows.extend(res)
    by_seed = {r["seed"]: r for r in rows}
    ordered = [by_seed[c["seed"]] for c in cases]

    by_act = {}
    for act in ("OVERGROWTH", "HIVE", "GLORY"):
        sub = [r for r in ordered if r["act"] == act]
        wins = [r for r in sub if r["won"]]
        by_act[act] = {
            "n": len(sub),
            "win_rate": len(wins) / max(1, len(sub)),
            "avg_hp_loss_on_win": float(np.mean([r["hp_loss"] for r in wins])) if wins else 0.0,
        }
    all_wins = [r for r in ordered if r["won"]]
    return {
        "win_rate": len(all_wins) / len(ordered),
        "wins": len(all_wins),
        "n": len(ordered),
        "avg_hp_loss_on_win": float(np.mean([r["hp_loss"] for r in all_wins])) if all_wins else 0.0,
        "by_act": by_act,
        "rows": ordered,
    }


def run_eval_7a(ckpt_path: Path, num_workers: int = 6) -> dict[str, Any]:
    out_dir = ROOT / "experiments" / "stage7a_multiact_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_7a = ROOT / "experiments" / "stage7a_combat_package"
    pkg_s4 = ROOT / "experiments" / "stage4_combat_package"

    print(f"=== Exporting Stage 7A Multi-Act Combat ONNX from {ckpt_path} ===")
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_arch" not in raw_ckpt:
        cfg_c = raw_ckpt.get("config", {})
        raw_ckpt["model_arch"] = {
            "spec": raw_ckpt["spec"],
            "card_emb_dim": 24,
            "relic_emb_dim": 16,
            "potion_emb_dim": 16,
            "state_hidden": int(cfg_c.get("state_hidden", 256)),
            "cand_hidden": int(cfg_c.get("cand_hidden", 96)),
        }
        torch.save(raw_ckpt, ckpt_path)
    export_stage2_onnx(ckpt_path, out_dir=pkg_7a)

    # 1. Standalone 300-fight Multi-Act Combat Benchmark (100 Act1 + 100 Act2 Hive + 100 Act3 Glory)
    print("\n=== Benchmark 1: 300 Blind Multi-Act Combats (100 A1 + 100 A2 Hive + 100 A3 Glory) ===")
    test_cases = load_or_build_7a_seeds()["test"]
    c_s4 = eval_onnx_on_cases(pkg_s4, test_cases, num_workers=num_workers)
    c_7a = eval_onnx_on_cases(pkg_7a, test_cases, num_workers=num_workers)
    for lbl, r in [("Stage 4 Act-1 Combat ONNX", c_s4), ("Stage 7A Multi-Act Combat ONNX", c_7a)]:
        ba = r["by_act"]
        print(
            f"  [{lbl:32s}] ALL={r['win_rate']*100:5.1f}% "
            f"| A1={ba['OVERGROWTH']['win_rate']*100:5.1f}% "
            f"| A2(Hive)={ba['HIVE']['win_rate']*100:5.1f}% "
            f"| A3(Glory)={ba['GLORY']['win_rate']*100:5.1f}% "
            f"| WinHPLoss={r['avg_hp_loss_on_win']:4.1f}"
        )
    combat_ci = paired_bootstrap_ci(
        np.array([1.0 if r["won"] else 0.0 for r in c_7a["rows"]])
        - np.array([1.0 if r["won"] else 0.0 for r in c_s4["rows"]])
    )
    print(f"  Δ300-Fight Win (7A vs Stage 4): {combat_ci['mean']*100:+.1f}% CI [{combat_ci['ci95_low']*100:+.1f}%, {combat_ci['ci95_high']*100:+.1f}%]")

    # 2. Locked 100-Seed Blind 3-Act Full Runs (pure apples-to-apples combat swap!)
    print("\n=== Benchmark 2: Locked 100 Blind 3-Act Full Runs (Same Macro · Swap Combat Only) ===")
    seeds_3act = load_stage6_seeds()["test"]
    run_arms = [
        ("Stage 6 Baseline (S4 Combat + S6 Macro)", pkg_s4, lambda: Stage6OnnxMacroPolicy()),
        ("7A Combat + Stage 6 3-Act Macro", pkg_7a, lambda: Stage6OnnxMacroPolicy()),
        ("7A Combat + Stage 5 Act-1 Macro", pkg_7a, lambda: Stage5OnnxMacroPolicy()),
        ("7A Combat + Heuristic Macro", pkg_7a, lambda: HeuristicMacroPolicy()),
    ]
    run_reports = {}
    ep_map = {}
    for lbl, cpkg, mf in run_arms:
        rep = evaluate_run_policy(
            seeds_3act,
            lambda cpkg=cpkg: Stage2OnnxCombatPolicy(package_dir=cpkg, conserve_potions=True),
            mf,
            name=lbl,
            target_acts=3,
            num_workers=num_workers,
        )
        eps = rep["episodes"]
        ep_map[lbl] = eps
        n = len(eps)
        a1 = sum(1 for e in eps if e["act_index"] >= 1 or e["cleared"])
        a2 = sum(1 for e in eps if e["act_index"] >= 2 or e["cleared"])
        v = sum(1 for e in eps if e["cleared"])
        death_act = Counter(e["act_index"] for e in eps if not e["cleared"])
        rep["act1_clear_rate"] = a1 / n
        rep["act2_clear_rate"] = a2 / n
        rep["victory_rate"] = v / n
        rep["victories"] = v
        rep["death_by_act"] = {f"act_{k+1}": death_act.get(k, 0) for k in range(3)}
        run_reports[lbl] = rep
        print(
            f"  [{lbl:42s}] Act1={a1:3d}% | Act2={a2:3d}% | 3-Act Victory={v:3d}% "
            f"| AvgFlr={rep['avg_total_floor']:5.2f} | Deaths(A1/A2/A3)={death_act.get(0,0)}/{death_act.get(1,0)}/{death_act.get(2,0)}"
        )

    base_s6_v = np.array([1.0 if e["cleared"] else 0.0 for e in ep_map["Stage 6 Baseline (S4 Combat + S6 Macro)"]])
    base_s6_a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in ep_map["Stage 6 Baseline (S4 Combat + S6 Macro)"]])
    paired_v = {}
    paired_a2 = {}
    for lbl in run_reports:
        if lbl.startswith("Stage 6 Baseline"):
            continue
        arr_v = np.array([1.0 if e["cleared"] else 0.0 for e in ep_map[lbl]])
        arr_a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in ep_map[lbl]])
        paired_v[lbl] = paired_bootstrap_ci(arr_v - base_s6_v)
        paired_a2[lbl] = paired_bootstrap_ci(arr_a2 - base_s6_a2)
        print(
            f"  Δ vs S6 Baseline [{lbl}]: "
            f"Act2 {paired_a2[lbl]['mean']*100:+.1f}% CI [{paired_a2[lbl]['ci95_low']*100:+.1f}%, {paired_a2[lbl]['ci95_high']*100:+.1f}%] | "
            f"3-Act Victory {paired_v[lbl]['mean']*100:+.1f}% CI [{paired_v[lbl]['ci95_low']*100:+.1f}%, {paired_v[lbl]['ci95_high']*100:+.1f}%]"
        )

    report = {
        "standalone_300": {
            "stage4": {k: v for k, v in c_s4.items() if k != "rows"},
            "stage7a": {k: v for k, v in c_7a.items() if k != "rows"},
            "paired_delta_win": combat_ci,
        },
        "full_3act_100": {
            "policies": {k: {mk: mv for mk, mv in v.items() if mk != "episodes"} for k, v in run_reports.items()},
            "paired_delta_act2": paired_a2,
            "paired_delta_victory": paired_v,
        },
    }
    save_json(report, out_dir / "stage7a_report.json")

    lines = [
        "# Optimization 7A · Multi-Act Combat RL Fine-Tuning Report (Act 1 + Act 2 Hive + Act 3 Glory)",
        "",
        "## 1. Standalone 300-Fight Multi-Act Combat Benchmark (100 Act 1 + 100 Act 2 + 100 Act 3)",
        "",
        "| Combat Model (Same 344K `SetCandidateActorCritic`) | Overall (300) | Act 1 Overgrowth | Act 2 Hive | Act 3 Glory | Win HP Loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Stage 4 Act-1 Combat ONNX | {c_s4['win_rate']*100:.1f}% | {c_s4['by_act']['OVERGROWTH']['win_rate']*100:.1f}% | {c_s4['by_act']['HIVE']['win_rate']*100:.1f}% | {c_s4['by_act']['GLORY']['win_rate']*100:.1f}% | {c_s4['avg_hp_loss_on_win']:.1f} |",
        f"| **Stage 7A Multi-Act Combat ONNX** | **{c_7a['win_rate']*100:.1f}%** | **{c_7a['by_act']['OVERGROWTH']['win_rate']*100:.1f}%** | **{c_7a['by_act']['HIVE']['win_rate']*100:.1f}%** | **{c_7a['by_act']['GLORY']['win_rate']*100:.1f}%** | **{c_7a['avg_hp_loss_on_win']:.1f}** |",
        "",
        f"- Paired ΔWin (300 fights): **`{combat_ci['mean']*100:+.1f}%`** (95% CI `[{combat_ci['ci95_low']*100:+.1f}%, {combat_ci['ci95_high']*100:+.1f}%]`)",
        "",
        "## 2. Locked 100 Blind 3-Act Full Runs (`contracts/stage6_3act_seeds.json`)",
        "",
        "| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Deaths (A1/A2/A3) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, r in run_reports.items():
        d = r["death_by_act"]
        lines.append(
            f"| {lbl} | {r['act1_clear_rate']*100:.0f}% | **{r['act2_clear_rate']*100:.0f}%** "
            f"| **{r['victory_rate']*100:.0f}%** ({r['victories']}/100) | {r['avg_total_floor']:.2f} "
            f"| {d['act_1']} / {d['act_2']} / {d['act_3']} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "experiments" / "stage7a_multiact_combat" / "seed_0" / "best.pt",
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_eval_7a(args.ckpt, num_workers=args.workers)


if __name__ == "__main__":
    main()
