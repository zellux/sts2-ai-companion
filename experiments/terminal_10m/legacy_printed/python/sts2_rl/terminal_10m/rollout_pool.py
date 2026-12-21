"""Multiprocess pipelined rollout pool for CurriculumEnv collection."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from contextlib import ExitStack
import json
import multiprocessing as mp
from operator import index as op_index
import os
import traceback
from typing import Any

import numpy as np
import torch

from combat import Combat
from .curriculum import CurriculumEnv, Progress
from .env import legal_actions
from .learning import Choice, Episode
from .model import RunTransformer
from .observation import Observation, RunEncoder, Tokens, collate


def _send_request(engine: Combat, request: dict[str, Any]) -> None:
    engine.process.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
    engine.process.stdin.flush()


def _recv_state(engine: Combat) -> dict[str, Any]:
    line = engine.process.stdout.readline()
    if not line:
        raise RuntimeError(f"engine exited: {engine.process.wait()}")
    state = json.loads(line)
    if "error" in state:
        raise ValueError(state["error"])
    return state


# One lengths vector per group. The feature matrix and every ID vector share
# these offsets, including groups with zero feature columns (relics).
_WireRows = list[Observation] | dict[str, tuple[list[int], np.ndarray, tuple[np.ndarray, ...]]]


def _pack_observations(observations: list[Observation]) -> _WireRows:
    """Send arrays per group instead of per row. Small tail batches use the original wire format."""
    if len(observations) < 6:
        return observations
    packed = {}
    for name in observations[0]:
        groups = [obs[name] for obs in observations]
        lengths = [len(g.features) for g in groups]
        features = np.concatenate([g.features for g in groups])
        ids = tuple(np.concatenate(column) for column in zip(*(g.ids for g in groups), strict=True))
        packed[name] = (lengths, features, ids)
    return packed


def _unpack_observations(packed: _WireRows) -> list[Observation]:
    if isinstance(packed, list):
        return packed
    rows: list[Observation] = [{} for _ in next(iter(packed.values()))[0]]
    for name, (lengths, features, ids) in packed.items():
        start = 0
        for row, size in zip(rows, lengths, strict=True):
            end = start + size
            row[name] = Tokens(features[start:end], tuple(x[start:end] for x in ids) if ids else ())
            start = end
    return rows


def _worker_main(conn, num_engines: int, max_steps: int,
                 p0: bool = False, history: bool = False, raw_cards: bool = False,
                 f6: bool = False, trace_damage: bool = False, f8: bool = False, card_instances: bool = False, remember_run: bool = False) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    encoder = RunEncoder(p0=p0, history=history, raw_cards=raw_cards, f6=f6, f8=f8, card_instances=card_instances, remember_run=remember_run)
    try:
        with ExitStack() as stack:
            engines = [stack.enter_context(Combat()) for _ in range(num_engines)]
            while True:
                cmd = conn.recv()
                if cmd is None:
                    break
                _, items, targets, packed = cmd

                def send_active(*prefix):
                    rows = [slot[6] for slot in active]
                    wire = _pack_observations(rows) if packed else rows
                    conn.send(("ok", (*prefix, [slot[1] for slot in active], wire, finished)))

                records: dict[str, Progress] = {}
                envs = [CurriculumEnv(e, max_steps, targets, records) for e in engines]
                pending = iter(items)
                active = []
                finished = []

                init_slots = []
                for env in envs:
                    nxt = next(pending, None)
                    if nxt is None:
                        break
                    idx, seed = nxt
                    env.target = env.targets[seed]
                    env.steps = 0
                    env.current = None
                    _send_request(
                        env.engine,
                        dict(op="run_reset", seed=seed, character="Ironclad", ascension=0, act1="Overgrowth", trace_damage=trace_damage),
                    )
                    init_slots.append((env, idx, seed))

                for env, idx, seed in init_slots:
                    st = _recv_state(env.engine)
                    tr = env._transition(st)
                    env.current = tr
                    env.progress = Progress(reached=tr.state["total_floor"])
                    records[seed] = env.progress
                    if not tr.done:
                        obs = encoder.encode(tr.state)
                        active.append([env, idx, seed, Counter(), 0, tr, obs])
                    else:
                        finished.append((idx, seed, tr, Counter(), 0, env.progress, None))

                send_active()

                while active:
                    actions = conn.recv()
                    if actions is None:
                        return
                    for slot, raw_action in zip(active, actions, strict=True):
                        env = slot[0]
                        action = op_index(raw_action)
                        if not 0 <= action < len(legal_actions(env.current.state)):
                            raise ValueError(f"illegal action index {action}")
                        _send_request(env.engine, dict(op="run_step", index=action, trace_damage=trace_damage))

                    next_active = []
                    need_reset = []
                    step_rewards = []
                    finished = []
                    for slot, action in zip(active, actions, strict=True):
                        env, idx, seed, phases, combat_exits, prev_tr, obs = slot
                        st = _recv_state(env.engine)
                        before = prev_tr.state
                        env.steps += 1
                        tr = env._transition(st)
                        env.current = tr
                        env.progress.observe(before, tr, env.steps, env.target)
                        phase = before["phase"]
                        phases[phase] += 1
                        if phase == "combat" and tr.state["phase"] != "combat":
                            combat_exits += 1
                        effects = encoder.advance(before, int(action), tr.state, obs) if encoder.history else None
                        step_rewards.append((tr.reward, effects))
                        if not tr.done:
                            obs = encoder.encode(tr.state)
                            slot[4] = combat_exits
                            slot[5] = tr
                            slot[6] = obs
                            next_active.append(slot)
                        else:
                            tail_obs = encoder.encode(tr.state) if tr.truncation == "step_limit" else None
                            finished.append((idx, seed, tr, phases, combat_exits, env.progress, tail_obs))
                            nxt = next(pending, None)
                            if nxt is not None:
                                n_idx, n_seed = nxt
                                env.target = env.targets[n_seed]
                                env.steps = 0
                                env.current = None
                                _send_request(
                                    env.engine,
                                    dict(op="run_reset", seed=n_seed, character="Ironclad", ascension=0, act1="Overgrowth", trace_damage=trace_damage),
                                )
                                need_reset.append((env, n_idx, n_seed))

                    for env, n_idx, n_seed in need_reset:
                        st = _recv_state(env.engine)
                        tr = env._transition(st)
                        env.current = tr
                        env.progress = Progress(reached=tr.state["total_floor"])
                        records[n_seed] = env.progress
                        if not tr.done:
                            obs = encoder.encode(tr.state)
                            next_active.append([env, n_idx, n_seed, Counter(), 0, tr, obs])
                        else:
                            finished.append((n_idx, n_seed, tr, Counter(), 0, env.progress, None))

                    active = next_active
                    send_active(step_rewards)
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except OSError:
            pass
    finally:
        conn.close()


def _recv_checked(conn):
    status, payload = conn.recv()
    if status != "ok":
        raise RuntimeError(f"rollout worker failed:\n{payload}")
    *prefix, rows, finished = payload
    return (*prefix, _unpack_observations(rows), finished)


class ParallelCurriculumPool:
    """Persistent pool of spawned CPU workers, each pipelining multiple Combat engines."""

    def __init__(self, procs: int, engines_per_proc: int, max_steps: int = 2500, *,
                 p0: bool = False, history: bool = False, raw_cards: bool = False,
                 f6: bool = False, trace_damage: bool = False, f8: bool = False, card_instances: bool = False, remember_run: bool = False) -> None:
        self.remember_run = remember_run
        self.trace_damage = trace_damage or remember_run
        self.f6 = f6
        self.f8 = f8
        self.card_instances = card_instances
        self.p0 = p0
        self.history = history
        self.raw_cards = raw_cards
        if procs < 1 or engines_per_proc < 1 or max_steps < 1:
            raise ValueError("procs, engines_per_proc, and max_steps must be positive")
        self.procs_count = procs
        self.engines_per_proc = engines_per_proc
        self.max_steps = max_steps
        self._procs: list[mp.Process] = []
        self._conns: list[Any] = []

    def __enter__(self) -> ParallelCurriculumPool:
        ctx = mp.get_context("spawn")
        try:
            for _ in range(self.procs_count):
                parent, child = ctx.Pipe()
                args = (child, self.engines_per_proc, self.max_steps, self.p0, self.history, self.raw_cards, self.f6, self.trace_damage, self.f8, self.card_instances, self.remember_run)
                proc = ctx.Process(target=_worker_main, args=args)
                proc.start()
                child.close()
                self._procs.append(proc)
                self._conns.append(parent)
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(None)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        self._conns.clear()
        self._procs.clear()

    def __exit__(self, *exc) -> None:
        self.close()

    @torch.no_grad()
    def collect(
        self,
        seeds: list[str],
        targets: dict[str, int],
        model: RunTransformer,
        device: torch.device,
        *,
        bf16: bool = False,
        greedy: bool = False,
        packed: bool = False,
    ) -> tuple[list[Episode], list[Progress]]:
        if not self._conns:
            raise RuntimeError("pool is not open")
        use_bf16 = bf16 and device.type == "cuda"
        n_procs = len(self._conns)
        chunks: list[list[tuple[int, str]]] = [[] for _ in range(n_procs)]
        for idx, seed in enumerate(seeds):
            chunks[idx % n_procs].append((idx, seed))

        obs_by_idx: list[list] = [[] for _ in range(len(seeds))]
        choices_by_idx: list[list[Choice]] = [[] for _ in range(len(seeds))]
        rewards_by_idx: list[list[float]] = [[] for _ in range(len(seeds))]
        completed: dict[int, Episode] = {}
        records: dict[str, Progress] = {}
        tail_obs_list: list[tuple[Episode, Any]] = []

        for conn, chunk in zip(self._conns, chunks, strict=True):
            if chunk:
                sub_targets = {seed: targets[seed] for _, seed in chunk}
                conn.send(("start", chunk, sub_targets, packed))

        active_conns = []
        for conn, chunk in zip(self._conns, chunks, strict=True):
            if not chunk:
                continue
            idxs, obs_list, finished = _recv_checked(conn)
            for f_idx, f_seed, tr, phases, ce, prog, tail in finished:
                records[f_seed] = prog
                ep = Episode(f_seed, tr, obs_by_idx[f_idx], choices_by_idx[f_idx], rewards_by_idx[f_idx], phases, ce)
                completed[f_idx] = ep
                if tail is not None:
                    tail_obs_list.append((ep, tail))
            if idxs:
                active_conns.append((conn, idxs, obs_list))

        multi_head = model.num_value_heads > 1 and model.value_logits
        while active_conns:
            all_obs = []
            counts = []
            for _, _, obs_list in active_conns:
                all_obs.extend(obs_list)
                counts.append(len(obs_list))
            batch_obs = collate(all_obs, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                policy, raw_value = model(batch_obs)
            actions = policy.logits.argmax(dim=-1) if greedy else policy.sample()
            log_probs = policy.log_prob(actions)
            if multi_head:
                probs = raw_value.sigmoid() if model.value_logits else raw_value
                a_list = actions.tolist()
                lp_list = log_probs.tolist()
                v_list = probs.tolist()
                pos = 0
                for (conn, idxs, obs_list), cnt in zip(active_conns, counts, strict=True):
                    sub_a = a_list[pos:pos + cnt]
                    sub_lp = lp_list[pos:pos + cnt]
                    sub_v = v_list[pos:pos + cnt]
                    pos += cnt
                    conn.send([int(a) for a in sub_a])
                    for idx, obs, a, lp, pv in zip(idxs, obs_list, sub_a, sub_lp, sub_v, strict=True):
                        obs_by_idx[idx].append(obs)
                        choices_by_idx[idx].append(Choice(int(a), lp, pv[-1], tuple(pv)))
            else:
                value = raw_value.squeeze(-1).sigmoid() if model.value_logits else raw_value
                choices = torch.stack((actions, log_probs, value), dim=1).tolist()
                pos = 0
                for (conn, idxs, obs_list), cnt in zip(active_conns, counts, strict=True):
                    sub_choices = choices[pos:pos + cnt]
                    pos += cnt
                    conn.send([int(c[0]) for c in sub_choices])
                    for idx, obs, (a, lp, v) in zip(idxs, obs_list, sub_choices, strict=True):
                        obs_by_idx[idx].append(obs)
                        choices_by_idx[idx].append(Choice(int(a), lp, v))

            next_conns = []
            for conn, prev_idxs, _ in active_conns:
                step_rewards, idxs, obs_list, finished = _recv_checked(conn)
                for idx, (r, effects) in zip(prev_idxs, step_rewards, strict=True):
                    if effects is not None:
                        choices = choices_by_idx[idx]
                        choices[-1] = replace(choices[-1], outcome=effects)
                    rewards_by_idx[idx].append(r)
                for f_idx, f_seed, tr, phases, ce, prog, tail in finished:
                    records[f_seed] = prog
                    ep = Episode(f_seed, tr, obs_by_idx[f_idx], choices_by_idx[f_idx], rewards_by_idx[f_idx], phases, ce)
                    completed[f_idx] = ep
                    if tail is not None:
                        tail_obs_list.append((ep, tail))
                if idxs:
                    next_conns.append((conn, idxs, obs_list))
            active_conns = next_conns

        if tail_obs_list:
            step_chunk = max(32, self.procs_count * self.engines_per_proc)
            for off in range(0, len(tail_obs_list), step_chunk):
                sub = tail_obs_list[off:off + step_chunk]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, raw_vals = model(collate([t for _, t in sub], device))
                if multi_head:
                    probs = raw_vals.sigmoid() if model.value_logits else raw_vals
                    for (ep, _), pv in zip(sub, probs.tolist(), strict=True):
                        ep.bootstrap_values = list(pv)
                        ep.bootstrap = pv[-1]
                else:
                    vals = raw_vals.squeeze(-1).sigmoid() if model.value_logits else raw_vals
                    for (ep, _), val in zip(sub, vals.tolist(), strict=True):
                        ep.bootstrap = val

        episodes = [completed[i] for i in range(len(seeds))]
        progress = [records[s] for s in seeds]
        return episodes, progress
