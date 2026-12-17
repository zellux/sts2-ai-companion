"""Bit-exact parity of the Rust combat-feature encoder (src/features.rs) vs the Python Stage2Encoder.

Plays whole runs (It-09 combat + It-10 macro, with epsilon-random combat actions so potions, card
choices and odd states are covered) and at every combat state compares, for every model input, the
Rust row against the Python encoding (with the conserve-potions mask), bit for bit.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.perf.feature_parity --n 50 --workers 12
"""
from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..stage2.env import OBS_KEYS
from ..optim.it11_macro_search import COMBAT, MACRO


def _check(args):
    seeds, eps = args
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    states = mismatches = skipped = 0
    first_bad = None
    with Combat() as eng:
        cp.attach_engine(eng)
        for s in seeds:
            rng = random.Random(s)
            st = eng.run_reset(s)
            mp.reset_episode()
            for _ in range(6000):
                ph = st["phase"]
                if ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    c = st["combat"]
                    if not c.get("actions"):
                        break
                    buf = eng.combat_features(conserve_potions=True)
                    if cp._can_encode(c) != (buf is not None):
                        mismatches += 1
                        first_bad = first_bad or (s, "can_encode")
                    elif buf is None:
                        skipped += 1
                    else:
                        states += 1
                        rust = cp.decode_rows(buf)[0]
                        py = cp.encode_masked(c)
                        for k in OBS_KEYS:
                            a, b = np.ascontiguousarray(rust[k]), py[k]
                            if a.shape != b.shape or a.tobytes() != b.astype(a.dtype).tobytes():
                                mismatches += 1
                                if first_bad is None:
                                    diff = np.argwhere(a != b.astype(a.dtype))[:5].tolist()
                                    first_bad = (s, k, diff)
                                break
                    a = rng.randrange(len(c["actions"])) if rng.random() < eps else cp.act(c)
                    st = eng.run_step(a)
                    continue
                if not st.get("actions"):
                    break
                st = eng.run_step(mp.act(st))
    return states, skipped, mismatches, first_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eps", type=float, default=0.15, help="probability of a random combat action")
    ap.add_argument("--prefix", default="FPAR")
    args = ap.parse_args()
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    chunks = [(seeds[k::args.workers], args.eps) for k in range(args.workers) if seeds[k::args.workers]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        res = list(ex.map(_check, chunks))
    states = sum(r[0] for r in res)
    skipped = sum(r[1] for r in res)
    bad = sum(r[2] for r in res)
    print(f"combat states compared: {states}, not encodable (both sides agree): {skipped}, mismatches: {bad}")
    for r in res:
        if r[3]:
            print("first mismatch:", r[3])
            break
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
