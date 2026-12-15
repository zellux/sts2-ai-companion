"""Stage 5 140-seed Blind Test Evaluator & Progressive Macro Ablation Report."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from combat import Combat
from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage4.macro_heuristic import HeuristicMacroPolicy
from ..stage4.protocol import load_stage4_seeds
from .model import MacroCandidateActorCritic
from .run_env import MACRO_TIERS
from .train_macro import RLMacroPolicy


def load_macro_ckpt(path: Path) -> tuple[MacroCandidateActorCritic, frozenset[str], dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MacroCandidateActorCritic(ckpt["spec"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    rl_phases = frozenset(ckpt["config"]["rl_phases"])
    return model, rl_phases, ckpt["config"]


def probe_behavioral_profile(
    seeds: list[str],
    macro_factory,
    combat_pkg: Path,
) -> dict[str, float]:
    """Measure key macro behavioral habits: card skip rate, heal vs smith ratio, elites, shop removals."""
    cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
    mp = macro_factory()
    card_picks = 0
    card_skips = 0
    rest_heals = 0
    rest_smiths = 0
    shop_removes = 0
    shop_buys = 0
    with Combat() as eng:
        for sd in seeds:
            mp.reset_episode()
            st = eng.run_reset(sd, character="Ironclad", ascension=0, act1="Overgrowth")
            for _ in range(2200):
                ph = st["phase"]
                if int(st["act_index"]) >= 1 or ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    cs = st["combat"]
                    if not cs.get("actions"):
                        break
                    st = eng.run_step(cp.act(cs))
                else:
                    acts = st.get("actions", [])
                    if not acts:
                        break
                    ai = mp.act(st)
                    a = acts[ai]
                    t = a.get("type")
                    if t == "pick_card":
                        card_picks += 1
                    elif t == "skip_reward" and a.get("reward_kind") == "card":
                        card_skips += 1
                    elif t == "rest_option":
                        if a.get("kind") == "HEAL":
                            rest_heals += 1
                        elif a.get("kind") == "SMITH":
                            rest_smiths += 1
                    elif t == "remove_card":
                        shop_removes += 1
                    elif t in ("buy_card", "buy_relic", "buy_potion"):
                        shop_buys += 1
                    st = eng.run_step(ai)
    n = max(1, len(seeds))
    return {
        "card_skip_rate": card_skips / max(1, card_picks + card_skips),
        "rest_heal_rate": rest_heals / max(1, rest_heals + rest_smiths),
        "avg_shop_removes": shop_removes / n,
        "avg_shop_buys": shop_buys / n,
    }


def run_stage5_eval(split: str = "test", num_workers: int = 6) -> dict[str, Any]:
    seeds_doc = load_stage4_seeds()
    seeds = seeds_doc[split]
    combat_pkg = ROOT / "experiments" / "stage4_combat_package"
    out_dir = ROOT / "experiments" / "stage5_macro"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms: list[tuple[str, Any]] = [
        ("Stage 4 Baseline (Heuristic Macro)", lambda: HeuristicMacroPolicy()),
    ]
    candidates = [
        ("Tier 1 · Rewards/Skip RL (BC+PPO)", ROOT / "experiments" / "stage5_rewards_bc_ppo" / "seed_0" / "best.pt"),
        ("Tier 2 · Rewards+Map+Rest RL (BC+PPO)", ROOT / "experiments" / "stage5_rewards_map_rest_bc_ppo" / "seed_0" / "best.pt"),
        ("Tier 3 · Full Macro RL (BC+PPO s0)", ROOT / "experiments" / "stage5_full_macro_bc_ppo" / "seed_0" / "best.pt"),
        ("Tier 3 · Full Macro RL (BC+PPO s1)", ROOT / "experiments" / "stage5_full_macro_bc_ppo" / "seed_1" / "best.pt"),
        ("Tier 3 · Full Macro RL (Scratch PPO)", ROOT / "experiments" / "stage5_full_macro_scratch_ppo" / "seed_0" / "best.pt"),
    ]
    loaded_models: dict[str, tuple[MacroCandidateActorCritic, frozenset[str], Path]] = {}
    for label, ckpt in candidates:
        if ckpt.exists():
            m, ph, _ = load_macro_ckpt(ckpt)
            loaded_models[label] = (m, ph, ckpt)
            arms.append((label, lambda m=m, ph=ph: RLMacroPolicy(m, ph, greedy=True)))

    reports: dict[str, dict[str, Any]] = {}
    behaviors: dict[str, dict[str, float]] = {}
    for label, mf in arms:
        rep = evaluate_run_policy(
            seeds,
            lambda: Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True),
            mf,
            name=label,
            target_acts=1,
            num_workers=num_workers,
        )
        beh = probe_behavioral_profile(seeds[:60], mf, combat_pkg)
        reports[label] = rep
        behaviors[label] = beh
        print(
            f"[{label:42s}] Clear={rep['clear_rate']*100:5.1f}% ({rep['clears']:3d}/{rep['n_runs']}) "
            f"| Flr={rep['avg_total_floor']:5.2f} | BossR={rep['boss_reach_rate']*100:5.1f}% "
            f"| BossC={rep['boss_conversion_rate']*100:5.1f}% | Deck={rep['avg_deck_size']:4.1f} "
            f"| Elites={rep['avg_elites']:.2f} | Skip={beh['card_skip_rate']*100:4.1f}% Heal={beh['rest_heal_rate']*100:4.1f}%"
        )

    base_arr = np.array([1.0 if r["cleared"] else 0.0 for r in reports["Stage 4 Baseline (Heuristic Macro)"]["episodes"]])
    paired_vs_base: dict[str, dict[str, float]] = {}
    for label, rep in reports.items():
        if label == "Stage 4 Baseline (Heuristic Macro)":
            continue
        arr = np.array([1.0 if r["cleared"] else 0.0 for r in rep["episodes"]])
        ci = paired_bootstrap_ci(arr - base_arr)
        paired_vs_base[label] = ci
        print(f"  Δ vs Heuristic [{label}]: {ci['mean']*100:+.1f}% CI [{ci['ci95_low']*100:+.1f}%, {ci['ci95_high']*100:+.1f}%]")

    best_rl_label = max(
        [k for k in reports if k != "Stage 4 Baseline (Heuristic Macro)"],
        key=lambda k: (reports[k]["clear_rate"], reports[k]["avg_total_floor"]),
    )

    payload = {
        "split": split,
        "n_seeds": len(seeds),
        "combat_backbone": "experiments/stage4_combat_package (hp_penalty s2 ONNX + Potion Conservation)",
        "best_macro_rl": best_rl_label,
        "best_macro_ckpt": str(loaded_models[best_rl_label][2].relative_to(ROOT)),
        "policies": {
            k: {
                **{mk: mv for mk, mv in v.items() if mk != "episodes"},
                "behavior": behaviors[k],
            }
            for k, v in reports.items()
        },
        "paired_vs_heuristic": paired_vs_base,
    }
    save_json(payload, out_dir / f"stage5_{split}.json")

    lines = [
        f"# Stage 5 Progressive Macro RL Benchmark ({split}, N={len(seeds)} blind Act 1 seeds, Ironclad A0)",
        "",
        "All arms share the exact same frozen Stage 4 Champion ONNX combat policy (`hp_penalty s2` + Potion Conservation) and identical seeds.",
        "",
        "| Macro Policy | Act 1 Clear | Δ vs Heuristic (95% CI) | Avg Floor | Boss Reach | Boss Conv | Avg Deck | Elites | Card Skip | Rest Heal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, rep in reports.items():
        beh = behaviors[label]
        if label in paired_vs_base:
            ci = paired_vs_base[label]
            ci_str = f"`{ci['mean']*100:+.1f}%` [{ci['ci95_low']*100:+.1f}%, {ci['ci95_high']*100:+.1f}%]"
        else:
            ci_str = "Baseline"
        lines.append(
            f"| {label} | **{rep['clear_rate']*100:.1f}%** ({rep['clears']}/{rep['n_runs']}) "
            f"| {ci_str} | {rep['avg_total_floor']:.2f} | {rep['boss_reach_rate']*100:.1f}% "
            f"| {rep['boss_conversion_rate']*100:.1f}% | {rep['avg_deck_size']:.1f} "
            f"| {rep['avg_elites']:.2f} | {beh['card_skip_rate']*100:.1f}% | {beh['rest_heal_rate']*100:.1f}% |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_stage5_eval(split=args.split, num_workers=args.workers)


if __name__ == "__main__":
    main()
