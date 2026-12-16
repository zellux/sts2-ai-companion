"""Iteration 8: Kaiser Crab harvest and focused evaluation.

The 1000-run weakness profile of the Iteration 7 stack (Combat v5 + It-07 macro, pure) showed
Kaiser Crab lost 70%. Both arms carry `CrabRage` (when one arm dies the other gains +6 Strength
and 99 block). A first read of the profile suggested spreading damage wins, but it measured damage
share at fight end, which leaks the outcome. `eval --target-rule` is the causal check: same card
choices, only the target overridden. Result on 246 dev Crab starts: model 30.3%, forced focus 32.1%,
forced spread 9.3% -> focusing is correct.

This module:
  * harvests real Act 2/3 combat starts from full runs of the It-07 stack (seed prefix chosen by
    the caller, so train and dev sets never overlap), keeping Kaiser Crab starts separately;
  * replays a fixed set of Kaiser Crab starts with a combat policy and reports win rate plus a
    focus metric (share of arm damage dealt to the arm that took most damage, measured when the
    first arm dies or the fight ends).

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_crab harvest --prefix S8HARV --n 1500 \
        --out experiments/it08_combat/harvest_train.json
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_crab eval \
        --cases experiments/it08_combat/harvest_dev.json --combat-pkg experiments/stage7g_combat_package
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

CRAB = "KAISER_CRAB_BOSS"
IT07_COMBAT = ROOT / "experiments" / "stage7g_combat_package"
IT07_MACRO = ROOT / "experiments" / "stage7g_macro_package"


def harvest(prefix: str, n_runs: int, workers: int = 14, combat_pkg: Path = IT07_COMBAT,
            macro_pkg: Path = IT07_MACRO, include_act1: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Act 2/3 combat starts from real runs. Returns {"normal", "hard", "crab"} lists."""
    seeds = [f"{prefix}{i}" for i in range(n_runs)]
    buckets = [seeds[i::workers] for i in range(workers)]

    def worker(chunk: list[str]):
        cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
        valid_cards = set(cp.protocol.card_to_idx.keys())
        valid_relics = set(cp.protocol.relic_to_idx.keys())
        valid_potions = set(cp.protocol.potion_to_idx.keys())
        mp = Cycle5OnnxMacroPolicy(macro_pkg)
        out = {"normal": [], "hard": [], "crab": []}
        with Combat() as eng:
            for s in chunk:
                st = eng.run_reset(s)
                mp.reset_episode()
                seen = None
                for _ in range(3000):
                    ph = st["phase"]
                    if ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        c = st["combat"]
                        act_i = int(st["act_index"])
                        fkey = (act_i, int(st["total_floor"]), c.get("encounter"))
                        if (act_i >= 1 or include_act1) and fkey != seen:
                            seen = fkey
                            deck = [
                                {"kind": ck["kind"], "upgraded": int(ck.get("upgraded", 0))}
                                for ck in st.get("deck", [])
                                if ck.get("kind") in valid_cards and ck.get("kind") != "MadScience"
                            ]
                            if 8 <= len(deck) <= 50:
                                item = {
                                    "run_seed": s,
                                    "act": ("OVERGROWTH", "HIVE", "GLORY")[min(act_i, 2)],
                                    "room": c.get("room", "Monster"),
                                    "encounter": c.get("encounter"),
                                    "hp": max(15, int(c["player"]["hp"])),
                                    "max_hp": int(c["player"]["max_hp"]),
                                    "max_energy": 3,  # engine re-applies +Energy relic hooks
                                    "obs_max_energy": int(c.get("max_energy", 3)),
                                    "deck": deck,
                                    "relics": [r["kind"] for r in st.get("relics", []) if r.get("kind") in valid_relics]
                                    or ["BurningBlood"],
                                    "potions": [p["kind"] for p in c.get("potions", []) if p.get("kind") in valid_potions],
                                }
                                if item["encounter"] == CRAB:
                                    out["crab"].append(item)
                                if act_i == 0:
                                    out.setdefault("act1", []).append(item)
                                elif item["room"] in ("Boss", "Elite") or item["act"] == "GLORY":
                                    out["hard"].append(item)
                                else:
                                    out["normal"].append(item)
                        if not c.get("actions"):
                            break
                        st = eng.run_step(cp.act(c))
                    else:
                        if not st.get("actions"):
                            break
                        st = eng.run_step(mp.act(st))
        return out

    res: dict[str, list[dict[str, Any]]] = {"normal": [], "hard": [], "crab": [], "act1": []}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for o in pool.map(worker, buckets):
            for k in res:
                res[k].extend(o.get(k, []))
    return res


def _arm_hp(st: dict[str, Any]) -> list[int]:
    return [max(0, int(e.get("hp", 0))) for e in st.get("enemies", [])]


def play_crab(policy, case: dict[str, Any], seed: int, eng: Combat) -> dict[str, Any]:
    """Play one Kaiser Crab fight; return won, focus share and HP left."""
    st = eng.reset(seed=seed, encounter=case["encounter"], hp=case["hp"], max_hp=case["max_hp"],
                   max_energy=case.get("max_energy", 3), deck=case["deck"], relics=case["relics"],
                   potions=case["potions"])
    init = _arm_hp(st)
    n_arms = len(init)
    first_death_dmg = None
    last = list(init)
    for _ in range(400):
        if st["status"] not in ("play", "decision") or not st.get("actions"):
            break
        st = eng.step(policy.act(st))
        hp = _arm_hp(st)
        if len(hp) == n_arms:
            last = hp
        if first_death_dmg is None and len(hp) == n_arms and any(h == 0 for h in hp):
            first_death_dmg = [i - h for i, h in zip(init, hp)]
        elif first_death_dmg is None and len(hp) < n_arms:
            first_death_dmg = [i - h for i, h in zip(init, last)]
    dmg = first_death_dmg or [i - h for i, h in zip(init, last)]
    tot = sum(max(0, d) for d in dmg)
    focus = (max(dmg) / tot) if tot > 0 and n_arms >= 2 else None
    return {
        "won": st["status"] == "won",
        "focus": focus,
        "arm_died_first": first_death_dmg is not None,
        "hp_left": int(st.get("player", {}).get("hp", 0)) if st["status"] == "won" else 0,
    }


class TargetOverridePolicy:
    """Causal test: keep the policy's card choice, override only its target.

    rule="spread": aim at the living arm with the most HP + block (keeps arm HP level).
    rule="focus":  aim at the living arm with the least HP + block (kills one arm first).
    """

    def __init__(self, base, rule: str):
        self.base, self.rule = base, rule

    def act(self, st: dict[str, Any]) -> int:
        idx = self.base.act(st)
        acts = st.get("actions", [])
        a = acts[idx]
        if a.get("type") != "play" or a.get("target") is None:
            return idx
        ehp = {int(e["id"]): int(e.get("hp", 0)) + int(e.get("block", 0)) for e in st.get("enemies", [])
               if int(e.get("hp", 0)) > 0}
        opts = [(j, b) for j, b in enumerate(acts)
                if b.get("type") == "play" and b.get("slot") == a.get("slot") and b.get("target") in ehp]
        if len(opts) < 2:
            return idx
        pick = max if self.rule == "spread" else min
        return pick(opts, key=lambda jb: ehp[jb[1]["target"]])[0]


def eval_crab(policy_factory, cases: list[dict[str, Any]], reps: int = 2, workers: int = 14) -> dict[str, Any]:
    jobs = [(i, r) for i in range(len(cases)) for r in range(reps)]
    buckets = [jobs[k::workers] for k in range(workers)]

    def worker(chunk):
        pol = policy_factory()
        out = []
        with Combat() as eng:
            for i, r in chunk:
                res = play_crab(pol, cases[i], seed=900001 + 7919 * i + r, eng=eng)
                res["case"], res["rep"] = i, r
                out.append(res)
        return out

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for o in pool.map(worker, buckets):
            rows.extend(o)
    rows.sort(key=lambda x: (x["case"], x["rep"]))
    n = len(rows)
    foc = [x for x in rows if x["focus"] is not None]
    spread = [x for x in foc if x["focus"] <= 0.65]
    focused = [x for x in foc if x["focus"] > 0.65]
    return {
        "n": n,
        "win_rate": sum(x["won"] for x in rows) / max(1, n),
        "mean_focus": sum(x["focus"] for x in foc) / max(1, len(foc)),
        "spread_share": len(spread) / max(1, len(foc)),
        "win_rate_spread": sum(x["won"] for x in spread) / max(1, len(spread)),
        "win_rate_focused": sum(x["won"] for x in focused) / max(1, len(focused)),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest")
    h.add_argument("--prefix", required=True)
    h.add_argument("--n", type=int, default=1500)
    h.add_argument("--workers", type=int, default=14)
    h.add_argument("--out", type=Path, required=True)
    h.add_argument("--include-act1", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--cases", type=Path, required=True)
    e.add_argument("--combat-pkg", type=Path, default=IT07_COMBAT)
    e.add_argument("--reps", type=int, default=2)
    e.add_argument("--workers", type=int, default=14)
    e.add_argument("--out", type=Path)
    e.add_argument("--target-rule", choices=["model", "spread", "focus"], default="model")
    a = ap.parse_args()
    if a.cmd == "harvest":
        res = harvest(a.prefix, a.n, a.workers, include_act1=a.include_act1)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res))
        print({k: len(v) for k, v in res.items()})
    else:
        cases = json.loads(a.cases.read_text())["crab"]
        def factory():
            base = Stage2OnnxCombatPolicy(package_dir=a.combat_pkg, conserve_potions=True)
            return base if a.target_rule == "model" else TargetOverridePolicy(base, a.target_rule)
        rep = eval_crab(factory, cases, a.reps, a.workers)
        rep["target_rule"] = a.target_rule
        print({k: v for k, v in rep.items() if k != "rows"})
        if a.out:
            save_json(rep, a.out)


if __name__ == "__main__":
    main()
