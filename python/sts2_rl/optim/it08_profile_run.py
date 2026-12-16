"""Whole-run weakness profile for a pure Combat + Macro stack over many seeds (parallel).

Collects per-run traces (every fight: encounter / room / act / HP before & after / potions used / won;
every macro decision type) and prints a weakness summary: where runs die, which encounters are the
deadliest relative to how often they are met, HP economy per act and room type, gold left unused,
deck growth, campfire / shop / card-reward behaviour, and Elite pathing.

Usage:
    PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it08_profile_run --n 1000 \
        --out experiments/it08_diag/profile_it07.json
"""
from __future__ import annotations

import argparse
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from combat import Combat
from ..eval import save_json
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

ACTS = ("A1", "A2", "A3")


def _trace_run(eng: Combat, cp, mp, seed: str) -> dict[str, Any]:
    st = eng.run_reset(seed)
    mp.reset_episode()
    if hasattr(cp, "reset_episode"):
        cp.reset_episode(zlib.crc32(seed.encode()))
    fights: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    act_entry: dict[int, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None
    end = "timeout"
    for _ in range(4000):
        ph = st["phase"]
        act = int(st["act_index"])
        if act not in act_entry and act < 3:
            act_entry[act] = {"hp": st["hp"], "max_hp": st["max_hp"], "deck": len(st["deck"]), "gold": st.get("gold", 0)}
        if act >= 3 or ph == "victory":
            end = "victory"
            break
        if ph in ("game_over", "stopped"):
            end = ph
            break
        if ph == "combat":
            cs = st["combat"]
            if cur is None or cur.get("done") or cur["encounter"] != cs.get("encounter"):
                cur = {
                    "act": act,
                    "floor": int(st.get("act_floor", 0)),
                    "encounter": cs.get("encounter"),
                    "room": cs.get("room"),
                    "hp0": int(cs["player"]["hp"]),
                    "max_hp": int(cs["player"]["max_hp"]),
                    "pots0": len(cs.get("potions", [])),
                    "done": False,
                }
            if not cs.get("actions"):
                break
            last_cs = cs
            if hasattr(cp, "set_act"):
                cp.set_act(act)
            st = eng.run_step(cp.act(cs))
            if st["phase"] != "combat" or st["combat"].get("encounter") != cur["encounter"]:
                lost = st["phase"] == "game_over"
                en = last_cs.get("enemies", [])
                cur.update(
                    done=True,
                    won=not lost,
                    hp1=0 if lost else int(st.get("hp", 0)),
                    pots1=len(last_cs.get("potions", [])) if lost else len(st.get("potions", [])),
                    rounds=int(last_cs.get("round", 0)),
                    enemy_left=(sum(max(0, int(e["hp"])) for e in en) / max(1, sum(max(1, int(e["max_hp"])) for e in en)))
                    if lost
                    else 0.0,
                )
                fights.append(dict(cur))
            continue
        acts = st.get("actions", [])
        if not acts:
            break
        a = mp.act(st)
        ch = acts[a]
        rec = {"act": act, "phase": ph, "type": ch.get("type"), "kind": ch.get("kind"), "hp": st["hp"],
               "max_hp": st["max_hp"], "gold": st.get("gold", 0), "deck": len(st["deck"])}
        if ph == "map":
            rec["room"] = ch.get("point_type")
            rec["options"] = sorted({str(x.get("point_type")) for x in acts})
        if ph == "shop":
            rec["offered"] = sorted({x.get("type") for x in acts})
        if ph == "rewards" and any(x.get("type") == "pick_card" for x in acts):
            rec["card"] = (ch.get("card") or {}).get("kind")
        decisions.append(rec)
        st = eng.run_step(a)
    return {
        "seed": seed,
        "end": end,
        "act": int(st.get("act_index", 0)),
        "floor": int(st.get("total_floor", 0)),
        "gold_end": int(st.get("gold", 0)),
        "deck_end": len(st.get("deck", [])),
        "relics_end": len(st.get("relics", [])),
        "act_entry": act_entry,
        "fights": fights,
        "decisions": decisions,
    }


def _worker(args) -> list[dict[str, Any]]:
    chunk, combat_pkg, macro_pkg, search = args
    mp = Cycle5OnnxMacroPolicy(macro_pkg)
    with Combat() as eng:
        if search:
            from .it08_search_run import ARMS
            from ..stage7_opt.infoset_search import InfosetSearchPolicy

            cp = InfosetSearchPolicy(eng, package_dir=combat_pkg, config=ARMS[search], conserve_potions=True, source="run")
        else:
            cp = Stage2OnnxCombatPolicy(package_dir=combat_pkg, conserve_potions=True)
        return [_trace_run(eng, cp, mp, s) for s in chunk]


def profile(combat_pkg: Path, macro_pkg: Path, n: int, workers: int, prefix: str, search: str | None = None,
            runs_out: Path | None = None) -> dict[str, Any]:
    """One process per worker (threads serialize on the GIL). `search` names an arm in it08_search_run.ARMS."""
    seeds = [f"{prefix}{i}" for i in range(n)]
    jobs = [(seeds[i::workers], combat_pkg, macro_pkg, search) for i in range(workers) if seeds[i::workers]]
    with ProcessPoolExecutor(workers) as ex:
        runs = [r for part in ex.map(_worker, jobs) for r in part]
    if runs_out is not None:
        save_json(runs, runs_out)
    return summarize(runs)


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(runs)
    out: dict[str, Any] = {"n": n}
    out["ends"] = dict(Counter(r["end"] for r in runs))
    deaths = [r for r in runs if r["end"] == "game_over"]
    # Where runs die: act x room
    death_where = Counter()
    killer = Counter()
    for r in deaths:
        f = r["fights"][-1] if r["fights"] else None
        if f:
            death_where[(ACTS[min(2, f["act"])], f["room"])] += 1
            killer[(ACTS[min(2, f["act"])], f["encounter"])] += 1
    out["death_by_act_room"] = {f"{a}/{rm}": v for (a, rm), v in death_where.most_common()}
    # Encounter lethality: deaths per meeting
    met = Counter()
    lost = Counter()
    for r in runs:
        for f in r["fights"]:
            k = (ACTS[min(2, f["act"])], f["room"], f["encounter"])
            met[k] += 1
            lost[k] += int(not f["won"])
    leth = [
        {"act": k[0], "room": k[1], "encounter": k[2], "met": met[k], "lost": lost[k], "loss_rate": lost[k] / met[k]}
        for k in met
        if met[k] >= 15
    ]
    out["deadliest_encounters"] = sorted(leth, key=lambda x: -x["lost"])[:15]
    out["highest_loss_rate_encounters"] = sorted(leth, key=lambda x: -x["loss_rate"])[:12]
    # HP economy: avg HP lost per won fight by act x room
    hp = defaultdict(list)
    for r in runs:
        for f in r["fights"]:
            if f["won"]:
                hp[(ACTS[min(2, f["act"])], f["room"])].append((f["hp0"] - f["hp1"]) / max(1, f["max_hp"]))
    out["hp_loss_pct_per_won_fight"] = {f"{a}/{rm}": round(100 * float(np.mean(v)), 1) for (a, rm), v in sorted(hp.items())}
    # Potions used per fight by act x room
    pu = defaultdict(list)
    for r in runs:
        for f in r["fights"]:
            pu[(ACTS[min(2, f["act"])], f["room"])].append(max(0, f["pots0"] - f["pots1"]))
    out["potions_used_per_fight"] = {f"{a}/{rm}": round(float(np.mean(v)), 2) for (a, rm), v in sorted(pu.items())}
    # Act entry state
    for a in (0, 1, 2):
        es = [r["act_entry"][a] for r in runs if a in r["act_entry"] or str(a) in r["act_entry"]]
        if es:
            out[f"entry_{ACTS[a]}"] = {k: round(float(np.mean([e[k] for e in es])), 1) for k in es[0]} | {"n": len(es)}
    # Gold economy
    out["gold_at_death_avg"] = round(float(np.mean([r["gold_end"] for r in deaths])), 1) if deaths else 0
    out["gold_at_death_ge_150"] = sum(1 for r in deaths if r["gold_end"] >= 150)
    out["gold_at_death_ge_300"] = sum(1 for r in deaths if r["gold_end"] >= 300)
    # Macro behaviour by act
    beh: dict[str, Any] = {}
    for a in (0, 1, 2):
        ds = [d for r in runs for d in r["decisions"] if d["act"] == a]
        rest = Counter(d["kind"] for d in ds if d["type"] == "rest_option")
        heal_hi = sum(1 for d in ds if d["type"] == "rest_option" and d["kind"] == "HEAL" and d["hp"] / max(1, d["max_hp"]) >= 0.8)
        smith_lo = sum(1 for d in ds if d["type"] == "rest_option" and d["kind"] == "SMITH" and d["hp"] / max(1, d["max_hp"]) < 0.5)
        picks = [d for d in ds if "card" in d]
        shop = [d for d in ds if d["phase"] == "shop"]
        maps = [d for d in ds if d["phase"] == "map"]
        elite_offered = sum(1 for d in maps if any("Elite" in o for o in d.get("options", [])))
        elite_taken = sum(1 for d in maps if "Elite" in str(d.get("room")))
        beh[ACTS[a]] = {
            "rest": dict(rest),
            "heal_at_ge80pct_hp": heal_hi,
            "smith_below_50pct_hp": smith_lo,
            "card_reward_pick_rate": round(sum(1 for d in picks if d["type"] == "pick_card") / max(1, len(picks)), 3),
            "top_picks": Counter(d["card"] for d in picks if d["type"] == "pick_card").most_common(8),
            "shop_actions": dict(Counter(d["type"] for d in shop)),
            "map_room_choices": dict(Counter(str(d.get("room")) for d in maps).most_common(8)),
            "elite_offered_choices": elite_offered,
            "elite_taken": elite_taken,
        }
    out["macro_by_act"] = beh
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combat-pkg", type=Path, default=ROOT / "experiments" / "stage7g_combat_package")
    ap.add_argument("--macro-pkg", type=Path, default=ROOT / "experiments" / "stage7g_macro_package")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--prefix", type=str, default="S7GDEV")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--search", default=None, help="search arm from it08_search_run.ARMS, e.g. search_elite_boss")
    ap.add_argument("--runs-out", type=Path, default=None, help="also save the raw per-run traces")
    args = ap.parse_args()
    rep = profile(args.combat_pkg, args.macro_pkg, args.n, args.workers, args.prefix, args.search, args.runs_out)
    import json

    print(json.dumps(rep, indent=1, default=str))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_json(rep, args.out)


if __name__ == "__main__":
    main()
