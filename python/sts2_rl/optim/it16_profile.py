"""Time the guarded F8 pool in a separate process without changing the trainer."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from functools import partial
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as clock
from unittest.mock import patch

import torch

from ..terminal_10m import checkpoint, f7, rollout_pool as pool
from ..terminal_10m.boss_bench import sha
from ..terminal_10m.curriculum import MULTI_HEAD
from ..terminal_10m.model import RunTransformer
from ..terminal_10m.observation import RunEncoder


def timed(stats, name, fn, *args, **kwargs):
    start = clock()
    result = fn(*args, **kwargs)
    stats[name] += clock() - start
    return result


def worker(folder, conn, *args):
    stats = Counter()
    guard = f7.InputGuard.__call__
    encode = RunEncoder.encode
    recv = conn.recv
    send = conn.send

    def receive():
        cmd = recv()
        if isinstance(cmd, tuple):
            stats.clear()
            stats["items"] = len(cmd[1])
        return cmd

    def transmit(msg):
        timed(stats, "send_s", send, msg)
        # Empty active rows mark the last response of this worker for the batch.
        if msg[0] == "ok" and not msg[1][-2]:
            Path(folder, f"{os.getpid()}.json").write_text(json.dumps(stats))

    def checked(self, state):
        timed(stats, "guard_s", guard, self, state)
        stats["checked"] += 1

    def encoded(self, state):
        return timed(stats, "encode_s", encode, self, state)

    with ExitStack() as stack:
        for obj, attr, fn in [(conn, "recv", receive), (conn, "send", transmit),
                              (f7.InputGuard, "__call__", checked), (RunEncoder, "encode", encoded)]:
            stack.enter_context(patch.object(obj, attr, fn))
        for name in ("_recv_state", "_send_request", "_pack_observations"):
            stack.enter_context(patch.object(pool, name, partial(timed, stats, name, getattr(pool, name))))
        pool._worker_main(conn, *args)


def available():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024


def trainer_phase(path=Path("target/terminal_10m_f8/run.log")):
    """Best-effort label for contention, based on the last trainer log line."""
    if not path.exists():
        return "other"
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 512))
        lines = log.readlines()
    phase = lines[-1].decode(errors="replace") if lines else ""
    return "collection" if "自然对局" in phase else "update" if "更新中" in phase else "other"


def measure(workers, seeds, model, device):
    stats = Counter()
    sizes = []
    phases = {}
    last = 0
    low = available()
    recv = pool._recv_checked

    def receive(conn):
        return timed(stats, "receive_s", recv, conn)

    def batch(rows, dev):
        nonlocal last, low
        if len(sizes) % 16 == 0:
            phases[len(sizes)] = [trainer_phase(), clock() - start, sum(sizes), stats.copy()]
        if len(sizes) % 64 == 0:
            low = min(low, available())
        if low < 900:
            raise MemoryError("Insufficient available RAM")
        sizes.append(len(rows))
        if len(sizes) == 201:
            stats["first200_s"] = clock() - start
        obs = timed(stats, "collate_s", original, rows, dev)
        last = clock()
        return obs

    # First send follows the device-to-host synchronization for sampled actions.
    def dispatch(actions, fn):
        nonlocal last
        if last:
            stats["policy_s"] += clock() - last
            last = 0
        return fn(actions)

    original = pool.collate
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    with ExitStack() as stack:
        stack.enter_context(patch.object(pool, "_recv_checked", receive))
        stack.enter_context(patch.object(pool, "collate", batch))
        for conn in workers._conns:
            send = conn.send
            stack.enter_context(patch.object(conn, "send", lambda msg, fn=send: dispatch(msg, fn)))
        start = clock()
        runs, _ = workers.collect(seeds, dict.fromkeys(seeds, MULTI_HEAD), model, device,
                                        bf16=True, packed=True)
        torch.cuda.synchronize()
        elapsed = clock() - start
    if len(runs) != len(seeds) or any(not r.end.terminated for r in runs):
        raise RuntimeError("incomplete episodes")
    n = sum(len(r.choices) for r in runs)
    if n != sum(sizes):
        raise ValueError("policy count mismatch")
    split = {}
    for a, b in zip(phases.values(), list(phases.values())[1:]):
        if a[0] == b[0]:
            block = split.setdefault(a[0], Counter())
            block.update(seconds=b[1]-a[1], n=b[2]-a[2], ticks=16)
            for key in ("receive_s", "collate_s", "policy_s"):
                block[key] += b[3][key]-a[3][key]
    stats = dict(stats, split=split)
    stats.update(dict(start=started, seconds=elapsed, decisions=n, dps=n/elapsed,
                      ticks=len(sizes), first200_n=sum(sizes[:200]), min_available_mib=low,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("procs", type=int)
    ap.add_argument("engines", type=int)
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--out", type=Path, default=Path("target/it16_profile"))
    args = ap.parse_args()
    if min(args.procs, args.engines) < 1 or args.games < args.procs * args.engines:
        ap.error("require positive worker counts and at least one game per engine")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    engine, digest = f7.preflight()
    path = Path("target/terminal_10m_f8/tier-040.pt")
    enc = RunEncoder(f6=True, event_offers=True)
    model = RunTransformer(enc, num_value_heads=5, value_logits=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-6, fused=True)
    _, step, cfg = checkpoint.load(path, model, opt, device)
    if (step != 40 or cfg["arm"] != "F8" or cfg["input_version"] != 3
            or cfg["vocabulary_sha256"] != digest):
        raise ValueError("incompatible F8 checkpoint")
    args.out.mkdir(exist_ok=True, parents=True)
    seeds = [f"PROFILEF8A{i}" for i in range(args.games)]
    with TemporaryDirectory() as folder:
        with patch.object(pool, "_worker_main", partial(worker, folder)), pool.ParallelCurriculumPool(
                args.procs, args.engines, f6=True, strict_run=(engine, args.out)) as workers:
            warm = [f"PROFILEW{i}" for i in range(args.procs)]
            workers.collect(warm, dict.fromkeys(warm, MULTI_HEAD), model, device, bf16=True, packed=True)
            result = measure(workers, seeds, model, device)
        totals = Counter()
        files = list(Path(folder).glob("*.json"))
        for p in files:
            totals.update(json.loads(p.read_text()))
        if (len(files) != args.procs or totals["items"] != len(seeds)
                or totals["checked"] != result["decisions"]):
            raise RuntimeError("incomplete input checks")
    result.update(procs=args.procs, engines=args.engines, games=len(seeds), worker_totals=dict(totals),
                  input_errors=0, checkpoint=sha(path), engine=sha(Path(engine)))
    print(json.dumps(result), flush=True)
    with (args.out / "results.jsonl").open("a") as out:
        print(json.dumps(result), file=out)


if __name__ == "__main__":
    main()
