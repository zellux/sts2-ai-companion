"""Stage 2 evaluation harness with per-room (Monster/Elite/Boss) breakdowns and paired CIs."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import random
from typing import Any

import numpy as np

from ..eval import _paired_ci, save_json
from .baselines import Stage2BasePolicy
from .env import Stage2CombatEnv
from .protocol import Stage2Protocol, load_stage2_protocol, load_stage2_seeds


@dataclass
class Stage2EvalSummary:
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
    avg_potions_used: float
    avg_choice_steps: float
    by_room: dict[str, dict[str, Any]]
    per_encounter: dict[str, dict[str, Any]]
    episodes: list[dict[str, Any]]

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
            "avg_potions_used": self.avg_potions_used,
            "avg_choice_steps": self.avg_choice_steps,
            "by_room": self.by_room,
            "per_encounter": self.per_encounter,
        }
        if include_episodes:
            d["episodes"] = self.episodes
        return d


def _eval_chunk(
    chunk: list[dict[str, Any]],
    policy: Stage2BasePolicy,
    protocol: Stage2Protocol,
) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    env = Stage2CombatEnv(protocol=protocol, reward_mode="sparse")
    try:
        for case in chunk:
            seed = int(case["seed"])
            rng = random.Random(seed * 65537 + 19)
            obs, _ = env.reset(case=case)
            terminated = False
            truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                act = policy.act(env.raw_state, obs, rng)
                obs, _, terminated, truncated, info = env.step(act)
            episodes.append(dict(info["episode_summary"]))
    finally:
        env.close()
    return episodes


def _summarize_group(eps: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(eps)
    w = sum(1 for x in eps if x["won"])
    l = sum(1 for x in eps if x["lost"])
    t = sum(1 for x in eps if x["truncated"])
    whl = [x["hp_loss"] for x in eps if x["won"]]
    return {
        "n": n,
        "wins": w,
        "win_rate": w / max(1, n),
        "loss_rate": l / max(1, n),
        "truncation_rate": t / max(1, n),
        "avg_hp_loss_on_win": float(np.mean(whl)) if whl else None,
        "avg_decisions": float(np.mean([x["steps"] for x in eps])) if eps else 0.0,
        "avg_potions_used": float(np.mean([x["potions_used"] for x in eps])) if eps else 0.0,
    }


def evaluate_stage2(
    policy: Stage2BasePolicy,
    split_name: str,
    *,
    workers: int = 8,
    seeds_data: dict[str, Any] | None = None,
    protocol: Stage2Protocol | None = None,
) -> Stage2EvalSummary:
    protocol = protocol or load_stage2_protocol()
    seeds_data = seeds_data or load_stage2_seeds()
    cases: list[dict[str, Any]] = list(seeds_data[split_name])
    n = len(cases)
    workers = max(1, min(workers, n))
    chunks = [cases[i::workers] for i in range(workers)]

    all_eps: list[dict[str, Any]] = []
    if workers == 1:
        all_eps.extend(_eval_chunk(chunks[0], policy, protocol))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_eval_chunk, ch, policy, protocol) for ch in chunks]
            for f in futs:
                all_eps.extend(f.result())

    order = {(int(c["seed"]), str(c["encounter"])): i for i, c in enumerate(cases)}
    all_eps.sort(key=lambda e: order[(int(e["seed"]), str(e["encounter"]))])

    wins = sum(1 for e in all_eps if e["won"])
    losses = sum(1 for e in all_eps if e["lost"])
    truncs = sum(1 for e in all_eps if e["truncated"])
    whl = [e["hp_loss"] for e in all_eps if e["won"]]

    by_room_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_enc_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in all_eps:
        by_room_raw[e["room"]].append(e)
        by_enc_raw[e["encounter"]].append(e)

    by_room = {r: _summarize_group(by_room_raw[r]) for r in ("Monster", "Elite", "Boss") if r in by_room_raw}
    per_enc = {enc: _summarize_group(eps) for enc, eps in sorted(by_enc_raw.items())}

    return Stage2EvalSummary(
        policy_name=policy.name,
        split_name=split_name,
        n_episodes=n,
        wins=wins,
        losses=losses,
        truncations=truncs,
        win_rate=wins / n,
        loss_rate=losses / n,
        truncation_rate=truncs / n,
        avg_hp_loss_on_win=float(np.mean(whl)) if whl else float("nan"),
        avg_decisions=float(np.mean([e["steps"] for e in all_eps])),
        avg_potions_used=float(np.mean([e["potions_used"] for e in all_eps])),
        avg_choice_steps=float(np.mean([e["decision_steps"] for e in all_eps])),
        by_room=by_room,
        per_encounter=per_enc,
        episodes=all_eps,
    )


def compare_stage2_paired(a: Stage2EvalSummary, b: Stage2EvalSummary) -> dict[str, Any]:
    assert len(a.episodes) == len(b.episodes)
    win_diffs = []
    hp_diffs_joint = []
    room_win_diffs: dict[str, list[float]] = defaultdict(list)
    for ea, eb in zip(a.episodes, b.episodes):
        assert ea["seed"] == eb["seed"] and ea["encounter"] == eb["encounter"]
        wd = float(ea["won"]) - float(eb["won"])
        win_diffs.append(wd)
        room_win_diffs[ea["room"]].append(wd)
        if ea["won"] and eb["won"]:
            hp_diffs_joint.append(float(ea["hp_loss"]) - float(eb["hp_loss"]))

    return {
        "policy_a": a.policy_name,
        "policy_b": b.policy_name,
        "split": a.split_name,
        "win_rate_a": a.win_rate,
        "win_rate_b": b.win_rate,
        "paired_win_rate_diff": _paired_ci(np.array(win_diffs, dtype=np.float64)),
        "paired_win_rate_diff_by_room": {
            r: _paired_ci(np.array(vals, dtype=np.float64)) for r, vals in room_win_diffs.items()
        },
        "joint_wins_count": len(hp_diffs_joint),
        "paired_hp_loss_diff_on_joint_wins": _paired_ci(np.array(hp_diffs_joint, dtype=np.float64)),
    }


def format_stage2_line(s: Stage2EvalSummary) -> str:
    rm = s.by_room
    m_wr = f"{rm['Monster']['win_rate']*100:4.1f}%" if "Monster" in rm else "  -  "
    e_wr = f"{rm['Elite']['win_rate']*100:4.1f}%" if "Elite" in rm else "  -  "
    b_wr = f"{rm['Boss']['win_rate']*100:4.1f}%" if "Boss" in rm else "  -  "
    return (
        f"[{s.split_name:17s}] {s.policy_name:24s} | "
        f"ALL={s.win_rate*100:5.1f}% (M={m_wr} E={e_wr} B={b_wr}) | "
        f"win_hp_loss={s.avg_hp_loss_on_win:5.2f} | pots={s.avg_potions_used:.2f} | steps={s.avg_decisions:4.1f}"
    )


__all__ = [
    "Stage2EvalSummary",
    "evaluate_stage2",
    "compare_stage2_paired",
    "format_stage2_line",
    "save_json",
]
