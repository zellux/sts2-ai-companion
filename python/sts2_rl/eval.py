"""Evaluation harness, failure logging, and paired statistical comparisons (M1/M2)."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from .baselines import BasePolicy
from .env import STS2CombatEnv
from .protocol import CombatProtocol, load_protocol, load_seeds


@dataclass
class EvalSummary:
    policy_name: str
    split_name: str
    n_episodes: int
    wins: int
    losses: int
    truncations: int
    win_rate: float
    loss_rate: float
    truncation_rate: float
    avg_hp_loss_on_win: float
    avg_decisions: float
    per_encounter: dict[str, dict[str, Any]]
    episodes: list[dict[str, Any]]
    sample_failures: list[dict[str, Any]]

    def to_dict(self, include_episodes: bool = True) -> dict[str, Any]:
        d = {
            "policy_name": self.policy_name,
            "split_name": self.split_name,
            "n_episodes": self.n_episodes,
            "wins": self.wins,
            "losses": self.losses,
            "truncations": self.truncations,
            "win_rate": self.win_rate,
            "loss_rate": self.loss_rate,
            "truncation_rate": self.truncation_rate,
            "avg_hp_loss_on_win": self.avg_hp_loss_on_win,
            "avg_decisions": self.avg_decisions,
            "per_encounter": self.per_encounter,
            "sample_failures": self.sample_failures,
        }
        if include_episodes:
            d["episodes"] = self.episodes
        return d


def _eval_chunk(
    chunk: list[dict[str, Any]],
    policy: BasePolicy,
    protocol: CombatProtocol,
    record_failures: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episodes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    env = STS2CombatEnv(
        encounters=protocol.seen_encounters,
        reward_mode="sparse",
        obs_mode="dict",
        protocol=protocol,
        record_trajectory=record_failures,
    )
    try:
        for item in chunk:
            seed = int(item["seed"])
            encounter = str(item["encounter"])
            rng = random.Random(seed * 65537 + 17)
            obs, _ = env.reset(options={"combat_seed": seed, "encounter": encounter})
            terminated = False
            truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                action = policy.act(
                    env.raw_state,
                    obs["state"],
                    obs["action_feats"],
                    obs["action_mask"].astype(bool),
                    rng,
                )
                obs, _, terminated, truncated, info = env.step(action)
            summary = dict(info["episode_summary"])
            episodes.append(summary)
            if record_failures and not summary["won"] and len(failures) < 5:
                log = env.episode_log
                if log is not None:
                    log_d = log.to_dict()
                    if log_d["first_anomaly_step"] is None:
                        log_d["first_anomaly_step"] = log_d["steps"]
                    failures.append(log_d)
    finally:
        env.close()
    return episodes, failures


def evaluate_policy(
    policy: BasePolicy,
    split_name: str,
    *,
    workers: int = 4,
    seeds_data: dict[str, Any] | None = None,
    protocol: CombatProtocol | None = None,
    record_failures: bool = True,
) -> EvalSummary:
    protocol = protocol or load_protocol()
    seeds_data = seeds_data or load_seeds()
    cases: list[dict[str, Any]] = list(seeds_data[split_name])
    n = len(cases)

    workers = max(1, min(workers, n))
    chunks = [cases[i::workers] for i in range(workers)]

    all_episodes: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    if workers == 1:
        ep, fl = _eval_chunk(chunks[0], policy, protocol, record_failures)
        all_episodes.extend(ep)
        all_failures.extend(fl)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_eval_chunk, ch, policy, protocol, record_failures)
                for ch in chunks
            ]
            for f in futs:
                ep, fl = f.result()
                all_episodes.extend(ep)
                all_failures.extend(fl)

    # Restore exact deterministic order by (seed, encounter)
    order = {(int(c["seed"]), str(c["encounter"])): idx for idx, c in enumerate(cases)}
    all_episodes.sort(key=lambda e: order[(int(e["seed"]), str(e["encounter"]))])
    all_failures.sort(key=lambda f: order[(int(f["seed"]), str(f["encounter"]))])
    all_failures = all_failures[:10]

    wins = sum(1 for e in all_episodes if e["won"])
    losses = sum(1 for e in all_episodes if e["lost"])
    truncs = sum(1 for e in all_episodes if e["truncated"])
    win_hp_losses = [e["hp_loss"] for e in all_episodes if e["won"]]
    avg_hp_loss_on_win = float(np.mean(win_hp_losses)) if win_hp_losses else float("nan")
    avg_decisions = float(np.mean([e["steps"] for e in all_episodes]))

    by_enc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in all_episodes:
        by_enc[e["encounter"]].append(e)

    per_enc: dict[str, dict[str, Any]] = {}
    for enc, eps in sorted(by_enc.items()):
        ew = sum(1 for x in eps if x["won"])
        el = sum(1 for x in eps if x["lost"])
        et = sum(1 for x in eps if x["truncated"])
        whl = [x["hp_loss"] for x in eps if x["won"]]
        per_enc[enc] = {
            "n": len(eps),
            "win_rate": ew / len(eps),
            "loss_rate": el / len(eps),
            "truncation_rate": et / len(eps),
            "avg_hp_loss_on_win": float(np.mean(whl)) if whl else None,
            "avg_decisions": float(np.mean([x["steps"] for x in eps])),
        }

    return EvalSummary(
        policy_name=policy.name,
        split_name=split_name,
        n_episodes=n,
        wins=wins,
        losses=losses,
        truncations=truncs,
        win_rate=wins / n,
        loss_rate=losses / n,
        truncation_rate=truncs / n,
        avg_hp_loss_on_win=avg_hp_loss_on_win,
        avg_decisions=avg_decisions,
        per_encounter=per_enc,
        episodes=all_episodes,
        sample_failures=all_failures,
    )


def _paired_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, float]:
    n = len(diffs)
    if n == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "n": 0}
    mean = float(np.mean(diffs))
    if n == 1:
        return {"mean": mean, "ci95_low": mean, "ci95_high": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    return {
        "mean": mean,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "normal_ci95_low": mean - 1.96 * se,
        "normal_ci95_high": mean + 1.96 * se,
        "se": se,
        "n": int(n),
    }


def compare_paired(a: EvalSummary, b: EvalSummary) -> dict[str, Any]:
    """Paired statistical comparison of policy A minus policy B on identical (seed, encounter) pairs."""
    assert len(a.episodes) == len(b.episodes), "episode counts must match"
    win_diffs = []
    hp_loss_diffs_both_won = []
    decision_diffs = []
    for ea, eb in zip(a.episodes, b.episodes):
        assert ea["seed"] == eb["seed"] and ea["encounter"] == eb["encounter"], "seed mismatch"
        win_diffs.append(float(ea["won"]) - float(eb["won"]))
        decision_diffs.append(float(ea["steps"]) - float(eb["steps"]))
        if ea["won"] and eb["won"]:
            hp_loss_diffs_both_won.append(float(ea["hp_loss"]) - float(eb["hp_loss"]))

    return {
        "policy_a": a.policy_name,
        "policy_b": b.policy_name,
        "split": a.split_name,
        "win_rate_a": a.win_rate,
        "win_rate_b": b.win_rate,
        "paired_win_rate_diff": _paired_ci(np.array(win_diffs, dtype=np.float64)),
        "joint_wins_count": len(hp_loss_diffs_both_won),
        "paired_hp_loss_diff_on_joint_wins": _paired_ci(
            np.array(hp_loss_diffs_both_won, dtype=np.float64)
        ),
        "paired_decisions_diff": _paired_ci(np.array(decision_diffs, dtype=np.float64)),
    }


def format_eval_line(s: EvalSummary) -> str:
    return (
        f"[{s.split_name:17s}] {s.policy_name:28s} | "
        f"win={s.win_rate*100:5.1f}% ({s.wins:3d}/{s.n_episodes}) | "
        f"loss={s.loss_rate*100:5.1f}% | trunc={s.truncation_rate*100:4.1f}% | "
        f"win_hp_loss={s.avg_hp_loss_on_win:5.2f} | steps={s.avg_decisions:5.1f}"
    )


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
