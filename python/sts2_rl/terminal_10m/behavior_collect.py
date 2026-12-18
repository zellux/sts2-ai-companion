"""Replay frozen F checkpoints on matched maps. Log only audit events in child processes."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from . import checkpoint, rollout_pool as pool
from .curriculum import VICTORY

STAGES = {
    "F": ("curriculum", 95),
    "F2": ("curriculum_boss", 74),
    "F2b": ("curriculum_boss512", 86),
    "F3a": ("curriculum_boss2", 20),
    "F3": ("curriculum_boss2", 35),
    "F4": ("mixed", 131),
    "R100": ("f5", 100),
    "R300": ("f5", 300),
    "R700": ("f5", 700),
    "R960": ("f5", 960),
    "R980": ("f5", 980),
    "R1100": ("f5", 1100),
    "R1220": ("f5", 1220),
}
ROOT = Path("target/behavior_f2")
_worker = pool._worker_main


def audit_worker(root, *args):
    send, recv = pool._send_request, pool._recv_state
    seeds, states, logs = {}, {}, {}

    def watch(e, r):
        if r["op"] == "run_reset":
            seeds[e] = [(root / "stage.txt").read_text(), r["seed"]]
            logs[e] = [["actions", []]]
        else:
            s = states[e]
            p = s["phase"]
            a = pool.legal_actions(s)
            j = r["index"]
            logs[e][0][1].append(j)
            if (
                p == "combat"
                and s["combat"]["room"] == "Boss"
                and s["act_index"] == 2
                and not any(z[0] == "boss" for z in logs[e])
            ):
                logs[e].append(
                    [
                        "boss",
                        s["boss_id"],
                        s["hp"],
                        s["max_hp"],
                        [x["id"] for x in s["deck"]],
                        [x["id"] for x in s["relics"]],
                        len(logs[e][0][1]) - 1,
                    ]
                )
            if p == "combat":
                logs[e].append(
                    [
                        p,
                        s["act_index"],
                        s["total_floor"],
                        s["combat"]["room"],
                        s["potions_held"],
                        a[j]["type"],
                        any(b["type"] == "potion" for b in a),
                    ]
                )
            elif (
                p in ("rewards", "map", "rest_site", "card_select", "shop", "ancient")
                or a[j]["type"] == "use_potion"
            ):
                logs[e].append(
                    [
                        p,
                        s["act_index"],
                        s["total_floor"],
                        s["hp"],
                        s["max_hp"],
                        s["potions_held"],
                        a,
                        j,
                    ]
                )
        return send(e, r)

    def read(e):
        s = recv(e)
        if (
            s["phase"] == "ancient"
            and s["act_index"] == 1
            and not any(z[0] == "deck" for z in logs[e])
        ):
            logs[e].append(
                ["deck", [(x["id"], x["card_type"], x["upgraded"]) for x in s["deck"]]]
            )
        if s["phase"] in ("victory", "game_over"):
            print(
                json.dumps(
                    [seeds[e], s["phase"], s["potions_held"], logs[e]],
                    separators=(",", ":"),
                ),
                file=f,
                flush=True,
            )
        states[e] = s
        return s

    with (
        (root / f"{os.getpid()}.jsonl").open("w") as f,
        patch.object(pool, "_send_request", watch),
        patch.object(pool, "_recv_state", read),
    ):
        _worker(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    torch.ones(1, device=device)
    with (
        patch.object(pool, "_worker_main", partial(audit_worker, args.out)),
        pool.ParallelCurriculumPool(6, 22, 2500) as workers,
    ):
        for label in args.stages:
            folder, n = STAGES[label]
            (args.out / "stage.txt").write_text(label)
            model = pool.RunTransformer(
                pool.RunEncoder(),
                num_value_heads=5 if folder == "f5" else 1,
                value_logits=folder == "f5",
            ).to(device)
            checkpoint.load_weights(
                Path(f"target/terminal_10m_{folder}/tier-{n:03}.pt"), model
            )
            model.eval()
            for j in range(args.batches):
                torch.manual_seed(34178 + j + args.offset)
                keys = [
                    f"FBEHAV{i + args.offset}"
                    for i in range(j * args.size, (j + 1) * args.size)
                ]
                games, progress = workers.collect(
                    keys,
                    dict.fromkeys(keys, VICTORY),
                    model,
                    device,
                    bf16=True,
                    packed=True,
                )
                assert all(g.summary()["truncation"] is None for g in games)
                print(
                    label,
                    j,
                    len(games),
                    sum(x.victory_floor is not None for x in progress),
                    flush=True,
                )
                del games, progress
                with (args.out / "order.txt").open("a") as order:
                    print(label, j, file=order)


if __name__ == "__main__":
    main()
