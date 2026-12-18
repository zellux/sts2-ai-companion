"""Fixed-budget It-09 combat search with It-12 swaps. Run with PYTHONHASHSEED=0."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time

from combat import Combat
from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.infoset_search import InfosetSearchPolicy, SearchConfig
from .it11_macro_search import COMBAT
from .it12_potions import PotionPolicy

OUT = ROOT / "experiments/it15_combat"
ARMS = {"pure": (), "boss": ("Boss",), "both": ("Elite", "Boss")}


def fight(engine, state, policy):
    used = []
    start = state["combat"]["player"]["hp"]
    for _ in range(2000):
        c = state["combat"]
        i = policy.act(c)
        a = c["actions"][i]
        if a["type"] == "potion":
            used.append(a["potion_kind"])
        state = engine.run_step(i)
        if state["phase"] != "combat":
            return state, dict(won=state["phase"] not in ("game_over", "stopped"),
                               loss=max(0, start - state["hp"]), used=used)
    raise RuntimeError("Combat step limit")


def play(engine, macro, pure, seed, rooms):
    search = InfosetSearchPolicy(engine, package_dir=COMBAT, conserve_potions=True, source="run",
                                 config=SearchConfig(worlds=6, rollout_depth=18, budget_ms=math.inf,
                                                     hp_penalty_coef=.35, only_rooms=frozenset(rooms)))
    search.reset_episode(abs(hash(seed)) & 0xffffffff)
    macro.reset_episode()
    state = engine.run_reset(seed, swap_potions=True)
    fights = []
    for _ in range(2000):
        if state["phase"] in ("victory", "game_over", "stopped"):
            break
        if state["phase"] != "combat":
            state = engine.run_step(macro.act(state))
            continue
        c = state["combat"]
        act, room = state["act_index"] + 1, c["room"]
        item = dict(act=act, room=room, enemy=c["encounter"], start=c["player"]["hp"],
                    potions=[p["kind"] for p in c["potions"]])
        if room in rooms:
            engine.run_save("fight")
            _, item["greedy"] = fight(engine, state, pure)
            state = engine.run_load("fight")
            if state["combat"] != c:
                raise RuntimeError("Restore mismatch")
            search.set_act(act-1)
            state, outcome = fight(engine, state, search)
        else:
            state, outcome = fight(engine, state, pure)
        fights.append(dict(item, **outcome))
    else:
        raise RuntimeError(f"Run step limit {seed}")
    return dict(won=state["phase"] == "victory", fights=fights, searched=search.search_triggered,
                overrides=search.override_count)


def batch(seeds):
    macro = PotionPolicy(ROOT / "experiments/it12_macro/r1/pkg")
    pure = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    with Combat() as engine:
        return [{name: play(engine, macro, pure, seed, rooms) for name, rooms in ARMS.items()} for seed in seeds]


if __name__ == "__main__":
    assert os.environ["PYTHONHASHSEED"] == "0"
    OUT.mkdir(exist_ok=True)
    seeds = [f"S12DEV{i}" for i in range(600)]
    start = time.monotonic()
    with ProcessPoolExecutor(14) as pool, (OUT / "runs.jsonl").open("w") as f:
        for j, rows in enumerate(pool.map(batch, [seeds[i:i+5] for i in range(0,len(seeds),5)])):
            for row in rows:
                f.write(json.dumps(row)+"\n")
            f.flush()
            if j % 10 == 0 or j == 119:
                print((j+1)*5, round(time.monotonic()-start, 1), flush=True)
