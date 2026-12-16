"""Iteration 9: harvest real Elite/Boss fight starts from the strongest stack (It-08 macro + Elite/Boss search).

Plays whole runs with the It-08 macro and the reproducible Elite/Boss search (one process per worker) and
saves the start of every Act 2/3 Elite and Boss fight and every Act 1 Boss fight, in the same case format
as `it08_crab.harvest` (usable by `Combat().reset(...)`).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_harvest --prefix S9HARV --n 3000 --out experiments/it09_data/harvest_train.json
  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_harvest --prefix S9HDEV --n 600 --out experiments/it09_data/harvest_dev.json
"""
from __future__ import annotations

import argparse
import collections
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
MACRO = ROOT / "experiments" / "it08_macro_package"
ACTS = ("OVERGROWTH", "HIVE", "GLORY")


def _keep(act_i: int, room: str) -> bool:
    return (act_i >= 1 and room in ("Elite", "Boss")) or (act_i == 0 and room == "Boss")


def _worker(args) -> list[dict[str, Any]]:
    chunk, search = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
    from .it08_search_run import ARMS

    mp = Cycle5OnnxMacroPolicy(MACRO)
    out: list[dict[str, Any]] = []
    with Combat() as eng:
        if search:
            cp = InfosetSearchPolicy(eng, package_dir=COMBAT, config=ARMS[search], conserve_potions=True, source="run")
        else:
            cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
        proto = cp.policy.protocol if search else cp.protocol
        valid_cards, valid_relics, valid_potions = set(proto.card_to_idx), set(proto.relic_to_idx), set(proto.potion_to_idx)
        for s in chunk:
            st = eng.run_reset(s)
            mp.reset_episode()
            if hasattr(cp, "reset_episode"):
                cp.reset_episode(zlib.crc32(s.encode()))
            seen = None
            for _ in range(4000):
                ph = st["phase"]
                if ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    c = st["combat"]
                    act_i = int(st["act_index"])
                    room = c.get("room", "Monster")
                    fkey = (act_i, int(st["total_floor"]), c.get("encounter"))
                    if fkey != seen:
                        seen = fkey
                        if _keep(act_i, room):
                            deck = [{"kind": ck["kind"], "upgraded": int(ck.get("upgraded", 0))}
                                    for ck in st.get("deck", [])
                                    if ck.get("kind") in valid_cards and ck.get("kind") != "MadScience"]
                            if 8 <= len(deck) <= 50:
                                out.append({
                                    "run_seed": s, "act": ACTS[min(act_i, 2)], "room": room,
                                    "encounter": c.get("encounter"),
                                    "hp": max(15, int(c["player"]["hp"])), "max_hp": int(c["player"]["max_hp"]),
                                    "max_energy": 3, "obs_max_energy": int(c.get("max_energy", 3)),
                                    "deck": deck,
                                    "relics": [r["kind"] for r in st.get("relics", []) if r.get("kind") in valid_relics] or ["BurningBlood"],
                                    "potions": [p["kind"] for p in c.get("potions", []) if p.get("kind") in valid_potions],
                                })
                    if not c.get("actions"):
                        break
                    if hasattr(cp, "set_act"):
                        cp.set_act(act_i)
                    st = eng.run_step(cp.act(c))
                else:
                    if not st.get("actions"):
                        break
                    st = eng.run_step(mp.act(st))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--search", default="search_elite_boss")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    jobs = [(seeds[i::args.workers], args.search) for i in range(args.workers) if seeds[i::args.workers]]
    with ProcessPoolExecutor(args.workers) as ex:
        cases = [c for part in ex.map(_worker, jobs) for c in part]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cases))
    print(len(cases), dict(collections.Counter((c["act"], c["room"]) for c in cases)))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
