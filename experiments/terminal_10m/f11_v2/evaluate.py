"""Fixed greedy evaluation for F11 v2 on the exact F11FIX000000+ panel.

Run from repository root with PYTHONPATH=python.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
import combat

from sts2_rl.terminal_10m import ancient_inputs, f7
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import collate
import sts2_rl.terminal_10m as runtime

runtime.__path__.append(str(Path(__file__).resolve().parent))
from sts2_rl.terminal_10m.ascension_v2 import AscensionV2Encoder, check  # noqa: E402

ROOT = Path("target/f11_v2_eval")
CPU = torch.device("cpu")


def panel(r: int) -> dict[int, int]:
    pairs = ((1, 2), (3, 4), (6, 7), (8, 9))
    extra = sum(pairs, ()) if r == 0 else pairs[(r // 100 - 1) % 4]
    return {0: 128, 5: 64, 10: 256, **{a: 32 for a in extra}}


def init(engine: str, weights: dict) -> None:
    global model, encoder
    torch.set_num_threads(1)
    encoder = AscensionV2Encoder(
        f6=True, event_offers=True, v5=True, guard=f7.configure(engine, ROOT)
    )
    model = RunTransformer(encoder, num_value_heads=6, value_logits=True)
    model.load_state_dict(weights)
    model.eval()


@torch.inference_mode()
def play(job: tuple[int, int]):
    level, offset = job
    with ExitStack() as stack:
        envs = [stack.enter_context(combat.Combat()) for _ in range(16)]
        states = {
            i: env.run_reset(f"F11FIX{offset + i:06}", ascension=level, swap_potions=True)
            for i, env in enumerate(envs)
        }
        wins, boss1_passes, checked = [], [], 0
        passed_b1 = set()
        for _ in range(2500):
            if not states:
                break
            for state in states.values():
                check(state, level)
            batch = collate([encoder.encode(s) for s in states.values()], CPU)
            pi, values = model(batch)
            if not torch.isfinite(values).all() or not torch.isfinite(pi.probs).all():
                raise ValueError("non-finite inference")
            checked += len(states)
            for i, act in zip(list(states), pi.logits.argmax(-1).tolist(), strict=True):
                before = states[i]
                nxt = envs[i].run_step(act)
                check(nxt, level)
                encoder.advance(before, nxt, act)
                if (
                    before["phase"] == "combat"
                    and before["act_index"] == 2
                    and before["combat"]["room"] == "Boss"
                    and nxt["phase"] not in ("combat", "game_over")
                ):
                    passed_b1.add(i)
                if nxt["phase"] in ("unsupported", "stopped"):
                    raise ValueError((level, offset + i, nxt["phase"]))
                if nxt["phase"] in ("victory", "game_over"):
                    if nxt["phase"] == "victory":
                        wins.append(offset + i)
                        passed_b1.add(i)
                    if i in passed_b1:
                        boss1_passes.append(offset + i)
                    del states[i]
                else:
                    states[i] = nxt
        return level, wins, boss1_passes, [offset + i for i in states], checked


def evaluate(r: int) -> None:
    path = ROOT / f"{r}.pt"
    engine, digest = f7.preflight()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["settings"]
    if not (
        ck["updates"] == r
        and cfg["experiment"] == "F11-v2"
        and cfg["visible_schema"] == ancient_inputs.schema(False)
        and cfg["vocabulary_sha256"] == digest
        and ck["input_version"] == cfg["input_version"] == 8
        and cfg["num_value_heads"] == 6
        and cfg["ascension_schema"] == hashlib.sha256(Path(__file__).with_name("ascension_v2.py").read_bytes()).hexdigest()
    ):
        raise ValueError("wrong checkpoint or schema")
    levels = panel(r)
    jobs = [(a, i) for a, n in levels.items() for i in range(0, n, 16)]
    result = {a: dict(scheduled=n, wins=[], boss1_passes=[], trunc=[], checked=0) for a, n in levels.items()}
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=init, initargs=(engine, ck["model"])
    ) as pool:
        for j, (a, wins, b1p, trunc, checked) in enumerate(pool.map(play, jobs)):
            result[a]["wins"].extend(wins)
            result[a]["boss1_passes"].extend(b1p)
            result[a]["trunc"].extend(trunc)
            result[a]["checked"] += checked
            print(r, j + 1, len(jobs), flush=True)
    base = json.loads((ROOT / "eval-0.json").read_text())["levels"] if r else {}
    summary = {}
    for a, row in result.items():
        before = base[str(a)] if r else row
        valid = set(range(row["scheduled"])) - set(row["trunc"]) - set(before["trunc"])
        prev, now = valid.intersection(before["wins"]), valid.intersection(row["wins"])
        b1_now = valid.intersection(row["boss1_passes"])
        summary[a] = dict(
            n=len(valid),
            wins=len(now),
            boss1_passes=len(b1_now),
            baseline=len(prev),
            gains=len(now - prev),
            losses=len(prev - now),
            scheduled=row["scheduled"],
            checked=row["checked"],
        )
    report = dict(round=r, sha=hashlib.sha256(path.read_bytes()).hexdigest(), levels=result, scores=summary)
    tmp = ROOT / "writing.json"
    tmp.write_text(json.dumps(report))
    tmp.replace(ROOT / f"eval-{r}.json")


if __name__ == "__main__":
    evaluate(int(sys.argv[1]))
