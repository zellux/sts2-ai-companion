"""Process-parallel vector env: one subprocess per env, same interface as the thread-pool vectors.

The engine and the observation encoders are Python-heavy, so thread pools serialize on the GIL
(It-08: 42 search runs took 29.9 s on 14 threads vs 9.9 s on 14 processes). This wrapper keeps the
existing step/reset contract:

  * combat style (`with_final=True`):  step -> (obs, final_obs, rews, terms, truncs, infos)
  * macro style  (`with_final=False`): step -> (obs, rews, terms, truncs, infos)

Each env auto-resets when an episode ends. `make_env` must be a picklable top-level callable;
it is called once in each child with `(index)`.
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Any, Callable

import numpy as np


def _worker(conn, make_env: Callable[[int], Any], index: int, with_final: bool) -> None:
    import torch

    torch.set_num_threads(1)
    env = make_env(index)
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                r = env.reset()
                conn.send(r[0] if isinstance(r, tuple) else r)
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(int(arg))
                final = obs if (term or trunc) else None
                if term or trunc:
                    r = env.reset()
                    obs = r[0] if isinstance(r, tuple) else r
                conn.send((obs, final, float(rew), bool(term), bool(trunc), info))
            elif cmd == "close":
                break
    finally:
        try:
            env.close()
        except Exception:
            pass
        conn.close()


class SubprocVecEnv:
    def __init__(self, make_env: Callable[[int], Any], num_envs: int, obs_keys, *, with_final: bool = True):
        ctx = mp.get_context("spawn")
        self.obs_keys = list(obs_keys)
        self.with_final = with_final
        self.conns, self.procs = [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, make_env, i, with_final), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def _stack(self, obs_list):
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in self.obs_keys}

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return self._stack([c.recv() for c in self.conns])

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", int(a)))
        out = [c.recv() for c in self.conns]
        obs_b = self._stack([o[0] for o in out])
        finals = [o[1] for o in out]
        rews = np.array([o[2] for o in out], dtype=np.float32)
        terms = np.array([o[3] for o in out], dtype=bool)
        truncs = np.array([o[4] for o in out], dtype=bool)
        infos = [o[5] for o in out]
        if self.with_final:
            return obs_b, finals, rews, terms, truncs, infos
        return obs_b, rews, terms, truncs, infos

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
