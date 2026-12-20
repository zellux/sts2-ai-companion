"""Paired Stage 6 dev runs using F8 progress counters and frozen greedy policies."""
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import multiprocessing as mp
import torch
import collect as c
from sts2_rl.terminal_10m.curriculum import CurriculumEnv, VICTORY
from sts2_rl.terminal_10m.learning import policy_episodes
from sts2_rl.stage6.protocol import STAGE6_SEEDS_PATH


class DevEnv(CurriculumEnv):
    boss = None

    def step(self, action):
        result = super().step(action)
        if c.final(result.state):
            self.boss = result.state["combat"]["encounter"]
        return result


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@torch.inference_mode()
def play(job):
    epoch, seeds = job
    if epoch:
        ck = torch.load(f"epoch-{epoch}.pt", map_location="cpu", weights_only=True)
        assert ck["arm"] == "F9A" and ck["input_version"] == 3 and ck["parent"] == str(c.WEIGHT)
        c.model.load_state_dict(ck["model"])
    with ExitStack() as stack:
        records = {}
        envs = [DevEnv(stack.enter_context(c.Combat()), 2500, VICTORY, records) for _ in seeds]
        runs = policy_episodes(envs, c.enc, seeds, c.model, c.CPU, greedy=True)
        result = []
        for run, env, seed in zip(runs, envs, seeds, strict=True):
            assert run.seed == seed
            p = records[seed]
            result.append(dict(seed=seed, phase=run.end.state["phase"], truncation=run.end.truncation,
                               steps=len(run.choices), first=p.first_win is not None, boss=env.boss,
                               arrivals=p.arrivals, passes=p.passes, cleared=p.cleared, reached=p.reached))
        return result


if __name__ == "__main__":
    seeds = json.loads(STAGE6_SEEDS_PATH.read_text())["dev"]
    assert len(set(seeds)) == len(seeds) == 60
    args = c.f7.preflight()
    c.init(*args)
    report = dict(split="stage6_dev", mode="greedy", search=False, character="Ironclad",
                  ascension=0, act1="Overgrowth", device="Mac Studio CPU FP32", max_steps=2500,
                  torch=str(torch.__version__), engine=digest(Path(args[0])), contract=args[1], models=[])
    with mp.get_context("spawn").Pool(10, initializer=c.init, initargs=args) as pool:
        for epoch,path in enumerate([c.WEIGHT]+[Path(f"epoch-{i}.pt") for i in range(1,4)]):
            ck = torch.load(path, map_location="meta", weights_only=True)
            start = now()
            print(start,path,flush=True)
            rows = sum(pool.map(play, [(epoch,seeds[i:i+6]) for i in range(0,60,6)]),[])
            report["models"].append(dict(epoch=epoch,step=ck["updates"],sha256=digest(path),
                                         started=start,finished=now(),runs=rows))
            print(epoch,sum(r["phase"]=="victory" for r in rows),now(),flush=True)
            tmp = Path("dev60.tmp")
            tmp.write_text(json.dumps(report,separators=(",",":")))
            tmp.replace("dev60.json")
