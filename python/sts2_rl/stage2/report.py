"""Aggregate Stage 2 experiments, paired 500-seed statistical tests, and Markdown report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..eval import save_json
from ..protocol import ROOT
from .eval import Stage2EvalSummary, compare_stage2_paired


def _load(path: Path) -> Stage2EvalSummary:
    d = json.loads(path.read_text(encoding="utf-8"))
    return Stage2EvalSummary(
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
        avg_potions_used=d["avg_potions_used"],
        avg_choice_steps=d["avg_choice_steps"],
        by_room=d["by_room"],
        per_encounter=d["per_encounter"],
        episodes=d["episodes"],
    )


def _fmt_ci(ci: dict[str, float], pct: bool = False) -> str:
    if pct:
        return f"{ci['mean']*100:+.1f}% [{ci['ci95_low']*100:+.1f}%, {ci['ci95_high']*100:+.1f}%]"
    return f"{ci['mean']:+.2f} [{ci['ci95_low']:+.2f}, {ci['ci95_high']:+.2f}]"


def build_stage2_report() -> dict[str, Any]:
    exp_dir = ROOT / "experiments"
    b_dir = exp_dir / "stage2_baselines"

    baselines = {
        split: {
            "random": _load(b_dir / f"stage2_random_{split}.json"),
            "heuristic": _load(b_dir / f"stage2_heuristic_{split}.json"),
        }
        for split in ("dev", "test", "unseen_encounters")
    }

    groups: dict[str, dict[int, dict[str, Stage2EvalSummary]]] = {}
    for mode in ("sparse", "hp_penalty"):
        md = exp_dir / f"stage2_ppo_{mode}"
        if not md.exists():
            continue
        groups[mode] = {}
        for seed in (0, 1, 2):
            sd = md / f"seed_{seed}"
            if (sd / "eval_test.json").exists():
                groups[mode][seed] = {
                    "dev": _load(sd / "eval_dev.json"),
                    "test": _load(sd / "eval_test.json"),
                    "unseen_encounters": _load(sd / "eval_unseen.json"),
                }

    report: dict[str, Any] = {"baselines": {}, "ppo_groups": {}, "paired_test": {}}
    for split, bm in baselines.items():
        report["baselines"][split] = {k: v.to_dict(include_episodes=False) for k, v in bm.items()}

    lines = [
        "# Stage 2 复杂战斗训练与评测报告",
        "",
        "## 1. Stage 2 数据与架构概览",
        "- **卡池 / 遗物 / 药水**：铁甲战士全部 85 张单人卡牌（含升级与状态/诅咒牌）、126 件遗物、48 种药水、战斗内选牌弹窗（`Choice`）与随机残血开局。",
        "- **遭遇与切分**：第一幕 Overgrowth 全部 22 个遭遇（17 个可见：13 普通 + 2 精英 + 2 Boss；5 个未见留出：3 普通 + 1 精英 `BYRDONIS_ELITE` + 1 Boss `VANTOM_BOSS`）。",
        "- **架构**：`SetCandidateActorCritic`（344K 参数）——共享 Card/Relic/Potion Embeddings + DeepSets 集合池化 + 敌人多头自注意力 + 跨候选上下文打分 + `-1e9` 严格掩码。",
        "",
        "## 2. 500 局盲测集（test：200 普通 + 150 精英 + 150 Boss）主表",
        "",
        "| 策略 | 总胜率 | 普通怪 | 精英 | Boss | 胜局掉血 | 平均用药 | vs Heuristic Δ胜率 (95% CI) | vs Heuristic 同胜局Δ掉血 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]

    def add_row(label: str, s: Stage2EvalSummary) -> dict[str, Any]:
        vs_r = compare_stage2_paired(s, baselines["test"]["random"])
        vs_h = compare_stage2_paired(s, baselines["test"]["heuristic"])
        rm = s.by_room
        lines.append(
            f"| {label} | **{s.win_rate*100:.1f}%** | {rm['Monster']['win_rate']*100:.1f}% | "
            f"{rm['Elite']['win_rate']*100:.1f}% | {rm['Boss']['win_rate']*100:.1f}% | "
            f"{s.avg_hp_loss_on_win:.2f} | {s.avg_potions_used:.2f} | "
            f"{_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} | "
            f"{_fmt_ci(vs_h['paired_hp_loss_diff_on_joint_wins'])} |"
        )
        return {"vs_random": vs_r, "vs_heuristic": vs_h}

    add_row("Stage2 Random", baselines["test"]["random"])
    add_row("Stage2 Heuristic", baselines["test"]["heuristic"])

    best_overall: tuple[float, str, int, Path] | None = None
    for mode, smap in groups.items():
        if not smap:
            continue
        wrs = [smap[s]["test"].win_rate for s in sorted(smap)]
        hps = [smap[s]["test"].avg_hp_loss_on_win for s in sorted(smap)]
        report["ppo_groups"][mode] = {
            "seeds": sorted(smap),
            "test_win_rate_mean": float(np.mean(wrs)),
            "test_win_rate_std": float(np.std(wrs)),
            "test_hp_loss_on_win_mean": float(np.mean(hps)),
        }
        for seed in sorted(smap):
            key = f"stage2_ppo_{mode}_s{seed}"
            report["paired_test"][key] = add_row(f"Stage2 PPO {mode} (s={seed})", smap[seed]["test"])
            dev_s = smap[seed]["dev"]
            score = dev_s.win_rate - 0.0005 * dev_s.avg_hp_loss_on_win
            ckpt = exp_dir / f"stage2_ppo_{mode}" / f"seed_{seed}" / "best.pt"
            if best_overall is None or score > best_overall[0]:
                best_overall = (score, mode, seed, ckpt)

    # Unseen encounters table (including unseen Elite & unseen Boss!)
    lines.extend([
        "",
        "## 3. 未见遭遇泛化（300 局：3 未见普通 + 未见精英 `BYRDONIS_ELITE` + 未见 Boss `VANTOM_BOSS`）",
        "",
        "| 策略 | 未见总胜率 | 未见普通 | 未见精英 (`BYRDONIS`) | 未见 Boss (`VANTOM`) | 胜局掉血 | vs Heuristic Δ胜率 (95% CI) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for label, s in [
        ("Stage2 Random", baselines["unseen_encounters"]["random"]),
        ("Stage2 Heuristic", baselines["unseen_encounters"]["heuristic"]),
    ]:
        vs_h = compare_stage2_paired(s, baselines["unseen_encounters"]["heuristic"])
        rm = s.by_room
        lines.append(
            f"| {label} | {s.win_rate*100:.1f}% | {rm['Monster']['win_rate']*100:.1f}% | "
            f"{rm['Elite']['win_rate']*100:.1f}% | {rm['Boss']['win_rate']*100:.1f}% | "
            f"{s.avg_hp_loss_on_win:.2f} | {_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} |"
        )
    for mode, smap in groups.items():
        for seed in sorted(smap):
            s = smap[seed]["unseen_encounters"]
            vs_h = compare_stage2_paired(s, baselines["unseen_encounters"]["heuristic"])
            rm = s.by_room
            lines.append(
                f"| Stage2 PPO {mode} (s={seed}) | **{s.win_rate*100:.1f}%** | {rm['Monster']['win_rate']*100:.1f}% | "
                f"{rm['Elite']['win_rate']*100:.1f}% | {rm['Boss']['win_rate']*100:.1f}% | "
                f"{s.avg_hp_loss_on_win:.2f} | {_fmt_ci(vs_h['paired_win_rate_diff'], pct=True)} |"
            )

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
        lines.extend([
            "",
            f"## 4. 按 dev 选出的最佳 Stage 2 模型（`stage2_ppo_{b_mode}_s{b_seed}`）分精英/Boss表现（test 500 局）",
            "",
            "| 遭遇 | 局数 | Random | Heuristic | Best Stage 2 PPO |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for enc in sorted(best_test.per_encounter):
            r_e = rand_test.per_encounter[enc]
            h_e = heur_test.per_encounter[enc]
            p_e = best_test.per_encounter[enc]
            lines.append(
                f"| `{enc}` | {p_e['n']} | {r_e['win_rate']*100:.1f}% | "
                f"{h_e['win_rate']*100:.1f}% | **{p_e['win_rate']*100:.1f}%** |"
            )

    md_path = exp_dir / "stage2_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(report, exp_dir / "stage2_report.json")
    print(f"Wrote {md_path} and {exp_dir / 'stage2_report.json'}")
    return report


if __name__ == "__main__":
    build_stage2_report()
