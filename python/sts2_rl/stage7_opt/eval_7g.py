"""Stage 7G: Combat v5 checkpoint selection (Full Run, 200 fresh dev seeds) + locked 100-seed benchmark.

  select: fixed-rule selection (no argmax over noisy dev scores): export the LAST checkpoint of seed 0
          as `stage7g_combat_package`. The last checkpoint of every seed is evaluated in full 3-Act runs
          (7F macro) on 200 fresh dev seeds (`S7GDEV*`) only to check the trend across seeds.
  final:  run the locked 100 blind test seeds once (pure + search arms), paired CIs vs 7F, and the
          Act 2 Boss deep-dive on the selected stack.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from ..eval import _paired_ci as paired_bootstrap_ci, save_json
from ..protocol import ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage4.eval_run import evaluate_run_policy
from ..stage6.protocol import load_stage6_seeds
from .diagnose_act2_boss import run_act2_boss_diagnosis
from .eval_7b import eval_3act_run_arm
from .export_7c import load_7c_combat_checkpoint
from .infoset_search import SearchConfig
from .protocol_7e import load_or_build_7e_protocol
from .train_7e_macro import Cycle5OnnxMacroPolicy

S7E_COMBAT = ROOT / "experiments" / "stage7e_combat_package"
S7F_MACRO = ROOT / "experiments" / "stage7f_macro_package"
S7G_COMBAT = ROOT / "experiments" / "stage7g_combat_package"
S7G_MACRO = ROOT / "experiments" / "stage7g_macro_package"
OUT_DIR = ROOT / "experiments" / "stage7g_eval"
DEV_SEEDS = [f"S7GDEV{i}" for i in range(200)]


class Torch7ECombatPolicy(Stage2OnnxCombatPolicy):
    """Same masking/fallback behaviour as the ONNX policy, but runs a 7E-vocab torch checkpoint."""

    def __init__(self, model, protocol, conserve_potions: bool = True):  # noqa: D107 - skip ONNX init
        from ..stage2.baselines import Stage2HeuristicPolicy

        self.protocol = protocol
        self.encoder = Stage2Encoder(protocol)
        self.conserve_potions = conserve_potions
        self.model = model
        self.fallback = Stage2HeuristicPolicy()
        self.fallback_rng = np.random.default_rng(0)
        self.fallback_count = 0
        self.total_decisions = 0

    def infer(self, combat_state: dict[str, Any]):
        if not self._can_encode(combat_state):
            return None
        from ..stage4.combat_policies import _should_mask_monster_potions

        obs = self.encoder.encode(combat_state, validate=False)
        if self.conserve_potions and _should_mask_monster_potions(combat_state):
            mask = obs["action_mask"].copy()
            for idx, act in enumerate(combat_state.get("actions", [])):
                if act.get("type") == "potion":
                    mask[idx] = False
            if mask.any():
                obs["action_mask"] = mask
        with torch.no_grad():
            logits, val = self.model(*[torch.from_numpy(obs[k]).unsqueeze(0) for k in OBS_KEYS])
            probs = torch.softmax(logits, dim=-1)
        n = len(combat_state["actions"])
        return logits[0].numpy()[:n], probs[0].numpy()[:n], float(val[0])


def _run_metrics(eps: list[dict[str, Any]]) -> dict[str, Any]:
    eps = sorted(eps, key=lambda e: e["seed"])
    a1 = np.array([1.0 if (e["act_index"] >= 1 or e["cleared"]) else 0.0 for e in eps])
    a2 = np.array([1.0 if (e["act_index"] >= 2 or e["cleared"]) else 0.0 for e in eps])
    v = np.array([1.0 if e["cleared"] else 0.0 for e in eps])
    return {
        "n": len(eps),
        "act1_clear_rate": float(a1.mean()),
        "act2_clear_rate": float(a2.mean()),
        "victory_rate": float(v.mean()),
        "victories": int(v.sum()),
        "victory_seeds": [e["seed"] for e in eps if e["cleared"]],
        "avg_total_floor": float(np.mean([e["total_floor"] for e in eps])),
        "timeouts": sum(1 for e in eps if e.get("phase") not in ("victory", "game_over")),
        "_a1": a1,
        "_a2": a2,
        "_v": v,
    }


def _eval_full_run(combat_factory, seeds: list[str], name: str, workers: int) -> dict[str, Any]:
    rep = evaluate_run_policy(
        seeds,
        combat_factory,
        lambda: Cycle5OnnxMacroPolicy(S7F_MACRO),
        name=name,
        target_acts=3,
        num_workers=workers,
    )
    return _run_metrics(rep["episodes"])


def _public(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def run_select(workers: int = 14) -> dict[str, Any]:
    torch.set_num_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protocol = load_or_build_7e_protocol()
    print(f"=== 7G select: Full Run on {len(DEV_SEEDS)} fresh dev seeds (7F macro, pure) ===", flush=True)

    base = _eval_full_run(
        lambda: Stage2OnnxCombatPolicy(package_dir=S7E_COMBAT, conserve_potions=True), DEV_SEEDS, "7e_v4", workers
    )
    print(f"  [7E Combat v4 baseline        ] {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in _public(base).items() if k != 'victory_seeds'})}", flush=True)

    rows = []
    ckpts = sorted((ROOT / "experiments" / "stage7g_combat").glob("seed_*/last.pt"))
    for ck in ckpts:
        model, ckpt = load_7c_combat_checkpoint(ck)
        model.eval()
        m = _eval_full_run(lambda: Torch7ECombatPolicy(model, protocol), DEV_SEEDS, ck.parent.name, workers)
        row = {"ckpt": str(ck.relative_to(ROOT)), "step": ckpt.get("step"), **_public(m),
               "a2_vs_base": paired_bootstrap_ci(m["_a2"] - base["_a2"])}
        rows.append(row)
        print(
            f"  [{ck.parent.name}/last ({row['step']})] A1={m['act1_clear_rate']*100:5.1f}% A2={m['act2_clear_rate']*100:5.1f}% "
            f"V={m['victories']:2d} flr={m['avg_total_floor']:.2f} to={m['timeouts']} "
            f"| dA2={row['a2_vs_base']['mean']*100:+.1f}% CI[{row['a2_vs_base']['ci95_low']*100:+.1f}, {row['a2_vs_base']['ci95_high']*100:+.1f}]",
            flush=True,
        )
    best = {"ckpt": "experiments/stage7g_combat/seed_0/last.pt"}
    print(f"\nSelected by fixed rule: {best['ckpt']}", flush=True)
    report = {"dev_seeds": f"S7GDEV0..S7GDEV{len(DEV_SEEDS)-1}", "baseline_7e_v4": _public(base), "candidates": rows, "selected": best["ckpt"]}
    save_json(report, OUT_DIR / "select_report.json")

    subprocess.run(
        [sys.executable, "-m", "sts2_rl.stage7_opt.train_7g_combat", "--export-ckpt", str(ROOT / best["ckpt"])],
        check=True,
        cwd=ROOT,
    )
    return report


def run_final(workers: int = 14) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_stage6_seeds()["test"]
    eb = SearchConfig(top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90, only_rooms=frozenset({"Elite", "Boss"}))
    ad = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1,
    )
    mf = lambda: Cycle5OnnxMacroPolicy(S7F_MACRO)  # noqa: E731
    arms = [
        ("7F (7E Combat v4 + 7F Macro · Pure)", S7E_COMBAT, None),
        ("7G (Combat v5 + 7F Macro · Pure)", S7G_COMBAT, None),
        ("7F + 7B Elite+Boss Search", S7E_COMBAT, eb),
        ("7G + 7B Elite+Boss Search", S7G_COMBAT, eb),
        ("7F + 7B Act-Adaptive Search", S7E_COMBAT, ad),
        ("7G + 7B Act-Adaptive Search", S7G_COMBAT, ad),
    ]
    print(f"=== 7G final: locked {len(seeds)} blind 3-Act test seeds ===", flush=True)
    res: dict[str, dict[str, Any]] = {}
    for label, pkg, cfg in arms:
        t0 = time.perf_counter()
        rep = eval_3act_run_arm(seeds, pkg, cfg, mf, num_workers=workers)
        m = _run_metrics(rep["episodes"])
        m["search_p95_ms"] = rep["latency"]["search_p95_ms"] if cfg else 0.0
        m["elapsed_s"] = time.perf_counter() - t0
        res[label] = m
        print(
            f"  [{label:38s}] A1={m['act1_clear_rate']*100:3.0f}% A2={m['act2_clear_rate']*100:3.0f}% "
            f"V={m['victories']:2d} flr={m['avg_total_floor']:.2f} to={m['timeouts']} p95={m['search_p95_ms']:.1f}ms",
            flush=True,
        )
    pairs = [
        ("7G (Combat v5 + 7F Macro · Pure)", "7F (7E Combat v4 + 7F Macro · Pure)"),
        ("7G + 7B Elite+Boss Search", "7F + 7B Elite+Boss Search"),
        ("7G + 7B Act-Adaptive Search", "7F + 7B Act-Adaptive Search"),
    ]
    cis = {}
    for a, b in pairs:
        for key, arr in (("act1", "_a1"), ("act2", "_a2"), ("victory", "_v")):
            cis[f"{key}: {a} vs {b}"] = paired_bootstrap_ci(res[a][arr] - res[b][arr])
    for k, v in cis.items():
        print(f"  {k}: {v['mean']*100:+.1f}% CI [{v['ci95_low']*100:+.1f}%, {v['ci95_high']*100:+.1f}%]", flush=True)

    print("\n=== Act 2 Boss deep-dive (7G pure) ===", flush=True)
    diag = run_act2_boss_diagnosis(combat_pkg=S7G_COMBAT, macro_pkg=S7F_MACRO, out_json=OUT_DIR / "act2_boss_7g.json")
    report = {
        "stage": "stage7g-combat-v5",
        "full_run": {k: _public(v) for k, v in res.items()},
        "paired_cis": cis,
        "act2_boss_7g": {k: v for k, v in diag.items() if k != "fights"},
    }
    save_json(report, OUT_DIR / "stage7g_report.json")
    print(f"\nSaved {OUT_DIR / 'stage7g_report.json'}", flush=True)
    return report


def run_final_full(workers: int = 14) -> dict[str, Any]:
    """Locked 100 test seeds: full 7G stack (Combat v5 + 7G Macro) vs 7F and vs Combat-only 7G."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_stage6_seeds()["test"]
    ad = SearchConfig(
        top_b=3, worlds=4, rollout_depth=16, budget_ms=40.0, conf_thresh=0.90,
        only_rooms=frozenset({"Elite", "Boss"}), search_all_from_act=1,
    )
    m7f = lambda: Cycle5OnnxMacroPolicy(S7F_MACRO)  # noqa: E731
    m7g = lambda: Cycle5OnnxMacroPolicy(S7G_MACRO)  # noqa: E731
    arms = [
        ("7F Full (7E Combat v4 + 7F Macro · Pure)", S7E_COMBAT, None, m7f),
        ("Combat v5 + 7F Macro (Pure)", S7G_COMBAT, None, m7f),
        ("7G Full (Combat v5 + 7G Macro · Pure)", S7G_COMBAT, None, m7g),
        ("7F Full + 7B Act-Adaptive Search", S7E_COMBAT, ad, m7f),
        ("7G Full + 7B Act-Adaptive Search", S7G_COMBAT, ad, m7g),
    ]
    print(f"=== 7G full-stack final: locked {len(seeds)} blind 3-Act test seeds ===", flush=True)
    res: dict[str, dict[str, Any]] = {}
    for label, pkg, cfg, mf in arms:
        rep = eval_3act_run_arm(seeds, pkg, cfg, mf, num_workers=workers)
        m = _run_metrics(rep["episodes"])
        m["search_p95_ms"] = rep["latency"]["search_p95_ms"] if cfg else 0.0
        res[label] = m
        print(
            f"  [{label:42s}] A1={m['act1_clear_rate']*100:3.0f}% A2={m['act2_clear_rate']*100:3.0f}% "
            f"V={m['victories']:2d} flr={m['avg_total_floor']:.2f} to={m['timeouts']} p95={m['search_p95_ms']:.1f}ms",
            flush=True,
        )
    pairs = [
        ("7G Full (Combat v5 + 7G Macro · Pure)", "7F Full (7E Combat v4 + 7F Macro · Pure)"),
        ("7G Full (Combat v5 + 7G Macro · Pure)", "Combat v5 + 7F Macro (Pure)"),
        ("7G Full + 7B Act-Adaptive Search", "7F Full + 7B Act-Adaptive Search"),
    ]
    cis = {}
    for a_, b_ in pairs:
        for key, arr in (("act1", "_a1"), ("act2", "_a2"), ("victory", "_v")):
            cis[f"{key}: {a_} vs {b_}"] = paired_bootstrap_ci(res[a_][arr] - res[b_][arr])
    for k, v in cis.items():
        print(f"  {k}: {v['mean']*100:+.1f}% CI [{v['ci95_low']*100:+.1f}%, {v['ci95_high']*100:+.1f}%]", flush=True)
    print("\n=== Act 2 Boss deep-dive (7G full pure) ===", flush=True)
    diag = run_act2_boss_diagnosis(combat_pkg=S7G_COMBAT, macro_pkg=S7G_MACRO, out_json=OUT_DIR / "act2_boss_7g_full.json")
    report = {
        "stage": "stage7g-full",
        "full_run": {k: _public(v) for k, v in res.items()},
        "paired_cis": cis,
        "act2_boss_7g_full": {k: v for k, v in diag.items() if k != "fights"},
    }
    save_json(report, OUT_DIR / "stage7g_full_report.json")
    return report


def run_dev_macro(workers: int = 14, n_dev: int = 1000) -> dict[str, Any]:
    """7G macro seeds (last checkpoint each) vs the 7F macro start, Combat v5, on n_dev fresh dev seeds."""
    from ..stage5.model import MacroCandidateActorCritic
    from .train_7e_macro import Cycle5RLMacroPolicy

    torch.set_num_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [f"S7GDEV{i}" for i in range(n_dev)]
    cands = {"7F macro (start)": ROOT / "experiments" / "stage7f_macro" / "from_7e_seed_0" / "best.pt"}
    for s_ in (0, 1, 2):
        cands[f"7G macro seed {s_} (last)"] = ROOT / "experiments" / "stage7g_macro" / f"from_7f_seed_{s_}" / "last.pt"
    print(f"=== 7G macro dev: {n_dev} fresh dev seeds, Combat v5, pure ===", flush=True)
    rows, base = {}, None
    for name, path in cands.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = MacroCandidateActorCritic(ck["spec"], state_hidden=224, cand_hidden=96)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        rep = evaluate_run_policy(
            seeds,
            lambda: Stage2OnnxCombatPolicy(package_dir=S7G_COMBAT, conserve_potions=True),
            lambda: Cycle5RLMacroPolicy(model, greedy=True),
            name=name, target_acts=3, num_workers=workers,
        )
        m = _run_metrics(rep["episodes"])
        if base is None:
            base = m
        ci2 = paired_bootstrap_ci(m["_a2"] - base["_a2"])
        civ = paired_bootstrap_ci(m["_v"] - base["_v"])
        rows[name] = {**_public(m), "a2_vs_start": ci2, "victory_vs_start": civ}
        print(
            f"  [{name:26s}] A1={m['act1_clear_rate']*100:5.1f}% A2={m['act2_clear_rate']*100:5.1f}% "
            f"V={m['victories']:3d} ({m['victory_rate']*100:.1f}%) flr={m['avg_total_floor']:.2f} to={m['timeouts']} "
            f"| dA2={ci2['mean']*100:+.1f}% [{ci2['ci95_low']*100:+.1f}, {ci2['ci95_high']*100:+.1f}] "
            f"dV={civ['mean']*100:+.1f}% [{civ['ci95_low']*100:+.1f}, {civ['ci95_high']*100:+.1f}]",
            flush=True,
        )
    for r in rows.values():
        r.pop("victory_seeds", None)
    save_json({"n_dev": n_dev, "combat": str(S7G_COMBAT.relative_to(ROOT)), "rows": rows}, OUT_DIR / "macro_dev1000_report.json")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "final", "final_full", "dev_macro"])
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    if args.mode == "select":
        run_select(args.workers)
    elif args.mode == "dev_macro":
        run_dev_macro(args.workers)
    elif args.mode == "final":
        run_final(args.workers)
    else:
        run_final_full(args.workers)


if __name__ == "__main__":
    main()
