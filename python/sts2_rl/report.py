"""Aggregate M1 + M2 experiments, run paired 500-seed statistical tests, and write report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .eval import EvalSummary, compare_paired, save_json
from .protocol import ROOT


def _load_eval_summary(path: Path) -> EvalSummary:
    d = json.loads(path.read_text(encoding="utf-8"))
    return EvalSummary(
        policy_name=d["policy_name"],
        split_name=d["split_name"],
        n_episodes=d["n_episodes"],
        wins=d["wins"],
        losses=d["losses"],
        truncations=d["truncations"],
        win_rate=d["win_rate"],
        loss_rate=d["loss_rate"],
        truncation_rate=d["truncation_rate"],
        avg_hp_loss_on_win=d["avg_hp_loss_on_win"],
        avg_decisions=d["avg_decisions"],
        per_encounter=d["per_encounter"],
        episodes=d["episodes"],
        sample_failures=d.get("sample_failures", []),
    )


def _fmt_ci(ci: dict[str, float], pct: bool = False) -> str:
    if pct:
        return f"{ci['mean']*100:+.1f}% [{ci['ci95_low']*100:+.1f}%, {ci['ci95_high']*100:+.1f}%]"
    return f"{ci['mean']:+.2f} [{ci['ci95_low']:+.2f}, {ci['ci95_high']:+.2f}]"


def build_m2_report() -> dict[str, Any]:
    exp_dir = ROOT / "experiments"
    m1_dir = exp_dir / "m1_baselines"

    baselines = {
        split: {
            "random": _load_eval_summary(m1_dir / f"random_legal_{split}.json"),
            "heuristic": _load_eval_summary(m1_dir / f"heuristic_lethal_defend_{split}.json"),
        }
        for split in ("dev", "test", "unseen_encounters")
    }

    sb3_dir = exp_dir / "m2_sb3_ref"
    sb3 = {}
    if (sb3_dir / "eval_test_seed0.json").exists():
        sb3 = {
            "dev": _load_eval_summary(sb3_dir / "eval_dev_seed0.json"),
            "test": _load_eval_summary(sb3_dir / "eval_test_seed0.json"),
            "unseen_encounters": _load_eval_summary(sb3_dir / "eval_unseen_seed0.json"),
        }

    groups: dict[str, dict[int, dict[str, EvalSummary]]] = {}
    for mode in ("sparse", "hp_penalty"):
        mode_dir = exp_dir / f"m2_ppo_{mode}"
        if not mode_dir.exists():
            continue
        groups[mode] = {}
        for seed in (0, 1, 2):
            sd = mode_dir / f"seed_{seed}"
            if (sd / "eval_test.json").exists():
                groups[mode][seed] = {
                    "dev": _load_eval_summary(sd / "eval_dev.json"),
                    "test": _load_eval_summary(sd / "eval_test.json"),
                    "unseen_encounters": _load_eval_summary(sd / "eval_unseen.json"),
                }

    report: dict[str, Any] = {"baselines": {}, "sb3_ref": {}, "ppo_groups": {}, "paired_test": {}}

    for split, bmap in baselines.items():
        report["baselines"][split] = {
            k: v.to_dict(include_episodes=False) for k, v in bmap.items()
        }
    if sb3:
        report["sb3_ref"] = {k: v.to_dict(include_episodes=False) for k, v in sb3.items()}

    lines = [
        "# M1 & M2 训练与评测报告",
        "",
        "## 1. 评测集与协议概览",
        "- 范围：铁甲战士（Ironclad）、进阶 0、第一幕 Overgrowth 普通战斗（16 个遭遇：13 个训练/开发/盲测，3 个未见遭遇留出）。",
        "- 互斥种子：`train` `[10000, 1000000)`，`dev` 200 局（1000–1199），`test` 500 局（2000–2499），`unseen_encounters` 300 局（3000–3299）。",
        "- 模型结构：CandidateActorCritic（小型 MLP，局面向量 + 候选特征逐一打分，填充位在 softmax 前置 `-1e9` 屏蔽，价值头仅读局面）。",
        "",
        "## 2. 500 局盲测集（test）主表",
        "",
        "| 策略 | 胜率 | 死亡率 | 截断率 | 胜局平均掉血 | 平均决策数 | vs Random Δ胜率 (95% CI) | vs Heuristic Δ胜率 (95% CI) | vs Heuristic 同胜局Δ掉血 (95% CI) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]

    def add_row(label: str, s: EvalSummary) -> dict[str, Any]:
        vs_r = compare_paired(s, baselines["test"]["random"])
        vs_h = compare_paired(s, baselines["test"]["heuristic"])
        lines.append(
            f"| {label} | {s.win_rate*100:.1f}% | {s.loss_rate*100:.1f}% | "
            f"{s.truncation_rate*100:.1f}% | {s.avg_hp_loss_on_win:.2f} | {s.avg_decisions:.1f} | "
            f"{_fmt_ci(vs_r['paired_win_rate_diff'], pct=True)} | "
            f"{_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} | "
            f"{_fmt_ci(vs_h['paired_hp_loss_diff_on_joint_wins'])} |"
        )
        return {"vs_random": vs_r, "vs_heuristic": vs_h}

    add_row("Random Legal", baselines["test"]["random"])
    add_row("Heuristic (斩杀+防御)", baselines["test"]["heuristic"])
    if sb3:
        report["paired_test"]["sb3_maskable_ppo_seed0"] = add_row(
            "SB3 MaskablePPO (ref)", sb3["test"]
        )

    best_overall: tuple[float, str, int, Path] | None = None

    for mode, seed_map in groups.items():
        if not seed_map:
            continue
        win_rates = [seed_map[s]["test"].win_rate for s in sorted(seed_map)]
        hp_losses = [seed_map[s]["test"].avg_hp_loss_on_win for s in sorted(seed_map)]
        steps_list = [seed_map[s]["test"].avg_decisions for s in sorted(seed_map)]
        report["ppo_groups"][mode] = {
            "seeds": sorted(seed_map),
            "test_win_rate_mean": float(np.mean(win_rates)),
            "test_win_rate_std": float(np.std(win_rates)),
            "test_hp_loss_on_win_mean": float(np.mean(hp_losses)),
            "test_avg_decisions_mean": float(np.mean(steps_list)),
        }
        for seed in sorted(seed_map):
            key = f"ppo_{mode}_seed{seed}"
            report["paired_test"][key] = add_row(f"PPO {mode} (seed {seed})", seed_map[seed]["test"])
            dev_s = seed_map[seed]["dev"]
            score = dev_s.win_rate - 0.001 * dev_s.avg_hp_loss_on_win
            ckpt_p = exp_dir / f"m2_ppo_{mode}" / f"seed_{seed}" / "best.pt"
            if best_overall is None or score > best_overall[0]:
                best_overall = (score, mode, seed, ckpt_p)

    # Multi-seed summary & ablation comparison (hp_penalty vs sparse)
    lines.extend(["", "## 3. 3 种子汇总与奖励消融（sparse vs hp_penalty）", ""])
    lines.append("| 配置 | 3 种子 test 胜率 (mean±std) | 3 种子胜局掉血 | 3 种子平均步数 | 3 种子 dev 胜率 | 3 种子未见遭遇胜率 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for mode, seed_map in groups.items():
        if not seed_map:
            continue
        tw = [seed_map[s]["test"].win_rate * 100 for s in sorted(seed_map)]
        th = [seed_map[s]["test"].avg_hp_loss_on_win for s in sorted(seed_map)]
        ts = [seed_map[s]["test"].avg_decisions for s in sorted(seed_map)]
        dw = [seed_map[s]["dev"].win_rate * 100 for s in sorted(seed_map)]
        uw = [seed_map[s]["unseen_encounters"].win_rate * 100 for s in sorted(seed_map)]
        lines.append(
            f"| PPO `{mode}` | {np.mean(tw):.1f}% ± {np.std(tw):.1f}% | "
            f"{np.mean(th):.2f} | {np.mean(ts):.1f} | {np.mean(dw):.1f}% | {np.mean(uw):.1f}% |"
        )

    if "hp_penalty" in groups and "sparse" in groups and groups["hp_penalty"] and groups["sparse"]:
        lines.extend(["", "配对消融对比（同种子 `hp_penalty` 减 `sparse`，500 局盲测集）：", ""])
        ablation_paired = {}
        for seed in sorted(set(groups["hp_penalty"]) & set(groups["sparse"])):
            comp = compare_paired(groups["hp_penalty"][seed]["test"], groups["sparse"][seed]["test"])
            ablation_paired[f"seed_{seed}"] = comp
            lines.append(
                f"- seed {seed}: Δ胜率 `{_fmt_ci(comp['paired_win_rate_diff'], pct=True)}` | "
                f"同胜局 Δ掉血 `{_fmt_ci(comp['paired_hp_loss_diff_on_joint_wins'])}` | "
                f"Δ决策步数 `{_fmt_ci(comp['paired_decisions_diff'])}`"
            )
        report["ablation_hp_penalty_vs_sparse"] = ablation_paired

    # Unseen encounters table
    lines.extend(["", "## 4. 未见遭遇泛化（300 局：SLIMES_WEAK / SLITHERING_STRANGLER / SNAPPING_JAXFRUIT）", ""])
    lines.append("| 策略 | 未见遭遇胜率 | 胜局平均掉血 | 平均决策数 | vs Heuristic Δ胜率 (95% CI) |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    for label, s in [
        ("Random Legal", baselines["unseen_encounters"]["random"]),
        ("Heuristic (斩杀+防御)", baselines["unseen_encounters"]["heuristic"]),
    ]:
        vs_h = compare_paired(s, baselines["unseen_encounters"]["heuristic"])
        lines.append(
            f"| {label} | {s.win_rate*100:.1f}% | {s.avg_hp_loss_on_win:.2f} | "
            f"{s.avg_decisions:.1f} | {_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} |"
        )
    if sb3:
        vs_h = compare_paired(sb3["unseen_encounters"], baselines["unseen_encounters"]["heuristic"])
        s = sb3["unseen_encounters"]
        lines.append(
            f"| SB3 MaskablePPO (ref) | {s.win_rate*100:.1f}% | {s.avg_hp_loss_on_win:.2f} | "
            f"{s.avg_decisions:.1f} | {_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} |"
        )
    for mode, seed_map in groups.items():
        for seed in sorted(seed_map):
            s = seed_map[seed]["unseen_encounters"]
            vs_h = compare_paired(s, baselines["unseen_encounters"]["heuristic"])
            lines.append(
                f"| PPO {mode} (seed {seed}) | {s.win_rate*100:.1f}% | {s.avg_hp_loss_on_win:.2f} | "
                f"{s.avg_decisions:.1f} | {_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} |"
            )

    # Best checkpoint per-encounter breakdown on test
    if best_overall is not None:
        _, b_mode, b_seed, b_ckpt = best_overall
        report["best_selected_on_dev"] = {
            "mode": b_mode,
            "seed": b_seed,
            "checkpoint": str(b_ckpt),
        }
        best_test = groups[b_mode][b_seed]["test"]
        heur_test = baselines["test"]["heuristic"]
        rand_test = baselines["test"]["random"]
        lines.extend(
            [
                "",
                f"## 5. 按 dev 选出的最佳模型（`ppo_{b_mode}_seed{b_seed}`）分遭遇表现（test 500 局）",
                "",
                "| 遭遇 | 局数 | Random 胜率 | Heuristic 胜率 (掉血) | Best PPO 胜率 (掉血) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for enc in sorted(best_test.per_encounter):
            r_e = rand_test.per_encounter[enc]
            h_e = heur_test.per_encounter[enc]
            p_e = best_test.per_encounter[enc]
            h_hp = f"{h_e['avg_hp_loss_on_win']:.1f}" if h_e["avg_hp_loss_on_win"] is not None else "-"
            p_hp = f"{p_e['avg_hp_loss_on_win']:.1f}" if p_e["avg_hp_loss_on_win"] is not None else "-"
            lines.append(
                f"| `{enc}` | {p_e['n']} | {r_e['win_rate']*100:.1f}% | "
                f"{h_e['win_rate']*100:.1f}% ({h_hp}) | **{p_e['win_rate']*100:.1f}%** ({p_hp}) |"
            )

    md_path = exp_dir / "m2_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(report, exp_dir / "m2_report.json")
    print(f"Wrote {md_path} and {exp_dir / 'm2_report.json'}")
    return report


if __name__ == "__main__":
    build_m2_report()
