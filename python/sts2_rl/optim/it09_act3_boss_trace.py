"""Iteration 9: round-by-round trace of Act 3 Boss fights (Test Subject, Queen, Aeonglass).

Plays real Act 3 Boss starts with Combat v5 (pure, or with the reproducible search teacher) and records per
round: damage dealt to each enemy kind (HP + Block removed), HP lost, cards played by type, attack targets,
the boss's Strength and the player's Weak/Frail/Vulnerable, status cards (Wither/Burn/Wound) in hand.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_act3_boss_trace --out experiments/it09_diag/act3_boss_trace.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..protocol import ROOT
from .it09_search_targets import TEACHER, _case_seed

COMBAT = ROOT / "experiments" / "stage7g_combat_package"
BOSSES = ("TEST_SUBJECT_BOSS", "QUEEN_BOSS", "AEONGLASS_BOSS")
STATUS = {"Wither", "Burn", "Wound", "Dazed", "Slimed", "Void"}


def _pw(cr, name):
    return next((int(v) for k, v in cr.get("powers", []) if k == name), 0)


def _ehp(st):
    return {e["id"]: (e["kind"], int(e["hp"]), int(e.get("block", 0))) for e in st.get("enemies", [])}


def _worker(args):
    chunk, arm, pkg = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.infoset_search import InfosetSearchPolicy

    out = []
    with Combat() as eng:
        pol = (InfosetSearchPolicy(eng, package_dir=Path(pkg), config=TEACHER, conserve_potions=True) if arm == "search"
               else Stage2OnnxCombatPolicy(package_dir=Path(pkg), conserve_potions=True))
        for ci, c in chunk:
            seed = _case_seed(c, ci)
            if arm == "search":
                pol.reset_episode(seed)
                pol.set_act(2)
            st = eng.reset(seed=seed, encounter=c["encounter"], hp=c["hp"], max_hp=c["max_hp"], max_energy=c.get("max_energy", 3),
                           deck=c["deck"], relics=c["relics"], potions=c["potions"])
            rounds, cur, last_round = [], None, None
            for _ in range(500):
                if st["status"] not in ("play", "decision") or not st.get("actions"):
                    break
                r = int(st.get("round", 0))
                if r != last_round:
                    if cur is not None:
                        cur["hp_end"] = int(st["player"]["hp"])
                        cur["enemy_end"] = _ehp(st)
                        rounds.append(cur)
                    p = st["player"]
                    boss = next((e for e in st["enemies"] if e["kind"] not in ("Torch Head Amalgam",)), st["enemies"][0])
                    cur = {"round": r, "hp_start": int(p["hp"]), "energy": int(st.get("max_energy", 3)),
                           "enemy_start": _ehp(st), "boss_str": _pw(boss, "Strength"),
                           "weak": _pw(p, "Weak"), "frail": _pw(p, "Frail"), "vuln": _pw(p, "Vulnerable"),
                           "str": _pw(p, "Strength"),
                           "status_in_hand": sum(1 for h in st.get("hand", []) if h.get("kind") in STATUS),
                           "played": collections.Counter(), "targets": collections.Counter()}
                    last_round = r
                a = pol.act(st)
                act = st["actions"][a]
                if act.get("type") == "play":
                    card = next((h for h in st.get("hand", []) if h.get("id") == act.get("card_id")), {})
                    cur["played"][card.get("card_type", "?")] += 1
                    if act.get("target") is not None and card.get("card_type") == "Attack":
                        kind = next((e["kind"] for e in st["enemies"] if e["id"] == act["target"]), "?")
                        cur["targets"][kind] += 1
                elif act.get("type") == "potion":
                    cur["played"]["Potion"] += 1
                st = eng.step(a)
            if cur is not None:
                cur["hp_end"] = int(st.get("player", {}).get("hp", 0))
                cur["enemy_end"] = _ehp(st)
                rounds.append(cur)
            for rd in rounds:
                dealt = {}
                for eid, (kind, hp0, b0) in rd["enemy_start"].items():
                    kind1, hp1, b1 = rd["enemy_end"].get(eid, (kind, 0, 0))
                    dealt[kind] = dealt.get(kind, 0) + max(0, hp0 - hp1)
                rd["dealt"] = dealt
                rd["hp_lost"] = max(0, rd["hp_start"] - rd["hp_end"])
                rd["played"] = dict(rd["played"])
                rd["targets"] = dict(rd["targets"])
                rd["enemy_start"] = {str(k): v for k, v in rd["enemy_start"].items()}
                rd["enemy_end"] = {str(k): v for k, v in rd["enemy_end"].items()}
            out.append({"case": ci, "encounter": c["encounter"], "won": st["status"] == "won", "rounds": rounds,
                        "deck_size": len(c["deck"]), "max_hp": c["max_hp"], "hp0": c["hp"],
                        "deck_types": dict(collections.Counter(d["kind"] for d in c["deck"]).most_common(40))})
    return out


def summarize(fights):
    res = {}
    for enc in BOSSES:
        fs = [f for f in fights if f["encounter"] == enc]
        if not fs:
            continue
        def agg(sel):
            rs = [rd for f in sel for rd in f["rounds"]]
            if not rs:
                return {}
            dealt = [sum(rd["dealt"].values()) for rd in rs]
            pl = collections.Counter()
            for rd in rs:
                pl.update(rd["played"])
            return {"fights": len(sel), "rounds_per_fight": round(len(rs) / len(sel), 2),
                    "dmg_per_round": round(float(np.mean(dealt)), 1),
                    "hp_lost_per_round": round(float(np.mean([rd["hp_lost"] for rd in rs])), 1),
                    "cards_per_round": {k: round(v / len(rs), 2) for k, v in pl.items()},
                    "boss_str_last": round(float(np.mean([f["rounds"][-1]["boss_str"] for f in sel if f["rounds"]])), 1),
                    "weak_frail_vuln_mid": [round(float(np.mean([rd[k] > 0 for rd in rs])), 2) for k in ("weak", "frail", "vuln")],
                    "status_in_hand": round(float(np.mean([rd["status_in_hand"] for rd in rs])), 2)}
        res[enc] = {"win": round(float(np.mean([f["won"] for f in fs])), 3), "won": agg([f for f in fs if f["won"]]),
                    "lost": agg([f for f in fs if not f["won"]])}
        # damage share by enemy kind over the whole fight
        share = collections.Counter()
        for f in fs:
            for rd in f["rounds"]:
                share.update(rd["dealt"])
        tot = sum(share.values()) or 1
        res[enc]["damage_share"] = {k: round(v / tot, 3) for k, v in share.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="pure", choices=["pure", "search"])
    ap.add_argument("--pkg", type=Path, default=COMBAT)
    ap.add_argument("--train-sample", type=int, default=600)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev = [c for c in json.loads((ROOT / "experiments/it09_data/harvest_dev.json").read_text()) if c["encounter"] in BOSSES]
    tr = [c for c in json.loads((ROOT / "experiments/it09_data/harvest_train.json").read_text()) if c["encounter"] in BOSSES]
    random.Random(0).shuffle(tr)
    cases = dev + tr[: args.train_sample]
    idx = list(enumerate(cases))
    jobs = [(idx[w::args.workers], args.arm, str(args.pkg)) for w in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as ex:
        fights = [f for part in ex.map(_worker, jobs) for f in part]
    summ = summarize(fights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arm": args.arm, "n": len(fights), "summary": summ, "fights": fights}) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
