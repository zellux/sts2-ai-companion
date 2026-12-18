"""Paired intervention on the first voluntary potion use in an Act 3 Elite fight."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .it15_combat import Combat, COMBAT, ROOT, OUT, PotionPolicy, Stage2OnnxCombatPolicy
from .it15_report import paired, mean


def play(eng, mp, cp, seed, reserve):
    mp.reset_episode()
    st = eng.run_reset(seed, swap_potions=True)
    trigger = slot = None
    result = dict(trigger=None, survived=False, reached=False, hp=0, potions=0)
    for _ in range(6000):
        if st["phase"] in ("victory", "game_over", "stopped"):
            result["won"] = st["phase"] == "victory"
            return result
        if st["phase"] != "combat":
            idx = mp.act(st)
        else:
            c = st["combat"]
            idx = cp.act(c)
            if st["act_index"] == 2 and c["room"] == "Boss" and not result["reached"]:
                result.update(reached=True, hp=c["player"]["hp"], potions=len(c["potions"]))
            if st["act_index"] == 2 and c["room"] == "Elite" and c["actions"][idx]["type"] == "potion":
                action = c["actions"][idx]
                if trigger is None or (reserve and action["slot"] == slot):
                    inference = cp.infer(c)
                    valid = [j for j, a in enumerate(c["actions"])
                             if a["type"] != "potion" or a["slot"] != action["slot"]]
                    if inference is not None and valid:
                        if trigger is None:
                            trigger = [st["total_floor"], c["encounter"], action["potion_kind"], action["slot"]]
                            result["trigger"] = trigger
                            slot = action["slot"]
                        if reserve:
                            idx = valid[int(np.argmax(inference[0][valid]))]
        st = eng.run_step(idx)
        if slot is not None and st["phase"] != "combat":
            result["survived"] = st["phase"] not in ("game_over", "stopped")
            slot = None
    raise RuntimeError(seed)


def batch(seeds):
    mp = PotionPolicy(ROOT / "experiments/it12_macro/r1/pkg")
    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    rows = []
    with Combat() as eng:
        for seed in seeds:
            base = play(eng, mp, cp, seed, False)
            alt = play(eng, mp, cp, seed, True) if base["trigger"] else base
            assert base["trigger"] == alt["trigger"]
            rows.append((base, alt))
    return rows


def main():
    seeds = [f"S12DEV{i}" for i in range(600)]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for group in pool.map(batch, [seeds[i:i+20] for i in range(0,len(seeds),20)]) for r in group]
    affected = [(a,b) for a,b in rows if a["trigger"]]
    both = [(a,b) for a,b in affected if a["reached"] and b["reached"]]
    report = dict(n=len(rows), triggered=len(affected), both_reached=len(both))
    for col, name in enumerate(("pure", "reserve")):
        report[name] = dict(wins=sum(r[col]["won"] for r in rows),
                            survived=sum(r[col]["survived"] for r in affected),
                            reached=sum(r[col]["reached"] for r in affected),
                            affected_wins=sum(r[col]["won"] for r in affected),
                            hp_both=mean([r[col]["hp"] for r in both]),
                            potions_both=mean([r[col]["potions"] for r in both]))
    report["change"] = paired([int(b["won"])-int(a["won"]) for a,b in rows])
    report["affected_change"] = paired([int(b["won"])-int(a["won"]) for a,b in affected])
    report["pure_wins_by_index"] = [i for i,(a,_) in enumerate(rows) if a["won"]]
    (OUT / "reserve.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
