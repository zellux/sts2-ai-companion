"""Iteration 11: fair rollout search over macro decisions, with the learned run value at the leaves.

At a macro decision (card reward, map / path, rest site, shop, Ancient, event) where the macro policy's
top-1 probability is below `conf`, each of the top-B candidates is tried in K sampled futures:
  run_load(root) -> [map root: run_reseed(world)] -> apply candidate -> play on with the current
  combat + macro policies -> at the first map screen run_reseed(world) (if not done) -> stop after H
  more floors, at the end of the act, or at the end of the run -> score the leaf.
run_reseed replaces everything hidden about the future (rewards, shops, events, `?` rooms, encounter
order, relic bags, combat RNG), so the search never sees the real future. Candidates share the K world
seeds (common random numbers). Leaf score = P(victory) from the It-11 run-value net + floor_w * predicted
final floor (/55); a finished run scores 1 (victory) or floor_w * floor / 55 (death).

Evaluated as a whole-run arm vs the same policies without search on the same seeds.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_macro_search --n 200 --out experiments/it11_search/dev200.json
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..eval import _paired_ci
from ..protocol import ROOT

COMBAT = ROOT / "experiments" / "it09_combat_package"
MACRO = ROOT / "experiments" / "it10_macro_package"
VALUE = ROOT / "experiments" / "it11_value" / "v1" / "value.pt"


@dataclass
class MacroSearchConfig:
    top_b: int = 3
    worlds: int = 8
    horizon: int = 4          # floors to play after the decision before scoring the leaf
    conf: float = 0.90        # search only when the policy's top-1 probability is below this
    floor_w: float = 0.05     # weight of the predicted final floor (/55) next to P(victory)
    prior_w: float = 0.0      # optional log-prior tie-breaker
    margin: float = 0.005     # override the policy only if the paired mean gain exceeds this ...
    z: float = 1.5            # ... and z standard errors (paired over the shared worlds)
    batched: bool = True      # run all B x K rollouts in lockstep (one engine request + one ONNX call per step)
    fast_features: bool = True  # batched only: combat inputs encoded in Rust (bit-identical), no JSON round trip
    value: str = ""           # run-value checkpoint for the leaves ("" = It-11 v1)


class RunValue:
    def __init__(self, path: Path = VALUE):
        import torch

        from .it11_value_model import RunValueNet

        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = RunValueNet(ck["spec"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.torch = torch

    def __call__(self, obs_list):
        t = self.torch
        with t.no_grad():
            sv = t.from_numpy(np.stack([o["state_vec"] for o in obs_list]).astype(np.float32))
            rel = t.from_numpy(np.stack([o["relic_ids"] for o in obs_list]).astype(np.int64))
            pot = t.from_numpy(np.stack([o["potion_ids"] for o in obs_list]).astype(np.int64))
            w, f = self.net(sv, rel, pot)
            return t.sigmoid(w).numpy(), f.numpy()


def strip_swaps(st):
    """The state without bridge "swap_potion" actions (listed last, so other indices are unchanged).

    The macro policies never saw these actions; only `MacroSearch.act_cands` evaluates them."""
    acts = st.get("actions") or []
    if not acts or acts[-1].get("type") != "swap_potion":
        return st
    return dict(st, actions=[a for a in acts if a.get("type") != "swap_potion"])


class _BranchMacroState:
    """Per-rollout macro-policy state: what rollout_mp.reset_episode() gives each sequential rollout."""

    def __init__(self):
        from ..stage4.macro_heuristic import HeuristicMacroPolicy
        from ..stage7_opt.train_7e_macro import CampfireLoopGuard

        self.heuristic = HeuristicMacroPolicy()
        self.guard = CampfireLoopGuard()


def _macro_act_batch(rmp, states, ctx) -> list[int]:
    """Same choices as Cycle5OnnxMacroPolicy.act per state (with per-branch guard / heuristic), one ONNX call."""
    from ..stage7_opt.train_7e_macro import MACRO_OBS_KEYS

    native_swaps = getattr(rmp, "native_swaps", False)
    if not native_swaps:
        states = [strip_swaps(st) for st in states]
    out = [0] * len(states)
    obs_rows, rows = [], []
    for j, (st, b) in enumerate(zip(states, ctx)):
        if (rmp._net_controlled(st) if native_swaps else MacroSearch._net_controlled(st)):
            obs_rows.append(rmp.encoder.encode(st))
            rows.append(j)
        else:
            out[j] = b.heuristic.act(st)
    if rows:
        lg_all, _, _ = rmp.session.run(None, {k: np.stack([o[k] for o in obs_rows], axis=0) for k in MACRO_OBS_KEYS})
        for r, j in enumerate(rows):
            st = states[j]
            lg = lg_all[r][: len(st["actions"])].copy()
            bad = ctx[j].guard.mask(st)
            if bad is not None:
                lg[bad] = -1e9
            out[j] = int(np.argmax(lg))
    for st, b, a in zip(states, ctx, out):
        b.guard.observe(st, a)
    return out


class MacroSearch:
    swap_potions = False

    def __init__(self, eng, cp, mp, rollout_mp, value: RunValue, cfg: MacroSearchConfig):
        self.eng, self.cp, self.mp, self.rmp, self.value, self.cfg = eng, cp, mp, rollout_mp, value, cfg
        self.record_encoder = mp.encoder
        self.searched = 0
        self.overrides = 0
        self.secs = 0.0
        self.by_phase: dict[str, list[int]] = {}
        self.records: list[dict] | None = None  # set to [] to log searched decisions for distillation

    def _policy_probs(self, st):
        mp = self.mp
        obs = mp.encoder.encode(st)
        from ..stage7_opt.train_7e_macro import MACRO_OBS_KEYS

        lg, _, _ = mp.session.run(None, {k: obs[k][None, :] for k in MACRO_OBS_KEYS})
        lg = lg[0][: len(st["actions"])].astype(np.float64)
        bad = mp.guard.mask(st)
        if bad is not None:
            lg[bad] = -1e9
        p = np.exp(lg - lg.max())
        return p / p.sum()

    @staticmethod
    def _net_controlled(st) -> bool:
        """True when the macro network (not its fallback heuristic) makes this decision."""
        from ..stage6.run_env import FULL_3ACT_PHASES, MAX_3ACT_ACTIONS

        acts = st.get("actions", [])
        return not (st["phase"] not in FULL_3ACT_PHASES or len(acts) <= 1 or len(acts) > MAX_3ACT_ACTIONS
                    or (st["phase"] == "rewards" and not any(a.get("type") == "pick_card" for a in acts)))

    def _rollout(self, cand: int, world_seed: int, root_is_map: bool, root_floor: int, root_act: int):
        eng, cp, rmp, cfg = self.eng, self.cp, self.rmp, self.cfg
        st = eng.run_load("root")
        rmp.reset_episode()
        reseeded = False
        if root_is_map:
            reseeded = eng.run_reseed(world_seed)
        st = eng.run_step(cand)
        for _ in range(3000):
            ph = st["phase"]
            if ph == "victory":
                return 1.0 + cfg.floor_w * 1.0, None
            if ph in ("game_over", "stopped"):
                return cfg.floor_w * float(st.get("total_floor", 0)) / 55.0, None
            if ph == "combat":
                c = st["combat"]
                if not c.get("actions"):
                    return 0.0, None
                st = eng.run_step(cp.act(c))
                continue
            acts = st.get("actions") or []
            if not acts:
                return 0.0, None
            if ph == "map":
                if not reseeded:
                    reseeded = eng.run_reseed(world_seed)
                fl, act = int(st.get("total_floor", 0)), int(st.get("act_index", 0))
                if fl - root_floor >= cfg.horizon or act > root_act:
                    return None, st  # leaf to be scored by V
            st = eng.run_step(rmp.act(st if getattr(rmp, "native_swaps", False) else strip_swaps(st)))
        return 0.0, None

    def _rollouts_batched(self, jobs, cands, wseeds, root_is_map: bool, root_floor: int, root_act: int):
        """All (candidate, world) rollouts of `_rollout` in lockstep; returns [(val, leaf)] in `jobs` order."""
        eng, cp, rmp, cfg = self.eng, self.cp, self.rmp, self.cfg
        n = len(jobs)
        fast = cfg.fast_features
        if fast and getattr(cp, "_rows_dtype", None) is None:
            cp.attach_engine(eng)

        def step(cmds):
            if fast:
                return eng.runs_step_fast(cmds, conserve_potions=cp.conserve_potions)
            return eng.runs_step(cmds), b""

        eng.runs_fork("root", n)
        first = []
        for ci, w in jobs:
            cmd = {"index": cands[ci]}
            if root_is_map:
                cmd["reseed"] = wseeds[w]
            first.append(cmd)
        sts, buf = step(first)
        reseeded = [bool(x.get("reseed_ok", False)) for x in sts]
        ctx = [_BranchMacroState() for _ in range(n)]
        res: list = [None] * n
        steps = [0] * n
        active = list(range(n))
        while active:
            cmb, mac, fst = [], [], []
            for i in active:
                st = sts[i]
                if steps[i] >= 3000:
                    res[i] = (0.0, None)
                    continue
                ph = st["phase"]
                if ph == "victory":
                    res[i] = (1.0 + cfg.floor_w * 1.0, None)
                    continue
                if ph in ("game_over", "stopped"):
                    res[i] = (cfg.floor_w * float(st.get("total_floor", 0)) / 55.0, None)
                    continue
                if ph == "combat":
                    if "fast" in st:  # encodable combat state; its features are row st["fast"] of buf
                        fst.append(i)
                    elif not st["combat"].get("actions"):
                        res[i] = (0.0, None)
                    else:
                        cmb.append(i)
                    continue
                if not (st.get("actions") or []):
                    res[i] = (0.0, None)
                    continue
                cmd = {}
                if ph == "map":
                    if not reseeded[i]:
                        cmd["reseed"] = wseeds[jobs[i][1]]
                    fl, act = int(st.get("total_floor", 0)), int(st.get("act_index", 0))
                    if fl - root_floor >= cfg.horizon or act > root_act:
                        res[i] = (None, st)  # leaf to be scored by V
                        continue
                mac.append((i, cmd))
            if not cmb and not mac and not fst:
                break
            cmds: list = [None] * n
            if fst:
                for i, a in zip(fst, cp.act_rows(buf, [sts[i]["fast"] for i in fst], [sts[i]["n_actions"] for i in fst])):
                    cmds[i] = {"index": a}
            for i, a in zip(cmb, cp.act_batch([sts[i]["combat"] for i in cmb]) if cmb else []):
                cmds[i] = {"index": a}
            if mac:
                for (i, cmd), a in zip(mac, _macro_act_batch(rmp, [sts[i] for i, _ in mac], [ctx[i] for i, _ in mac])):
                    cmd["index"] = a
                    cmds[i] = cmd
            new, buf = step(cmds)
            active = [i for i in range(n) if cmds[i] is not None]
            for i in active:
                sts[i] = new[i]
                steps[i] += 1
                if "reseed" in cmds[i]:
                    reseeded[i] = bool(new[i].get("reseed_ok", False))
        return res

    def act_cands(self, st, run_seed: str, i_ref: int, extra: list[int]) -> int:
        """Search a fixed candidate set: the reference action `i_ref` and `extra` (e.g. potion swaps)."""
        cands = [i_ref] + [i for i in extra if i != i_ref]
        if len(cands) <= 1:
            return i_ref
        p = np.full(len(st["actions"]), 1.0 / len(st["actions"]))
        return self._search(st, run_seed, cands, i_ref, p)

    def act(self, st, run_seed: str) -> int:
        st = strip_swaps(st)
        acts = st.get("actions") or []
        i_pol = self.mp.act(st)
        if len(acts) <= 1 or st["phase"] in ("combat",):
            return i_pol
        try:
            p = self._policy_probs(st)
        except Exception:
            return i_pol
        if p.max() >= self.cfg.conf:
            return i_pol
        cands = [int(i) for i in np.argsort(-p)[: self.cfg.top_b] if p[i] > 1e-4 or i == i_pol]
        if i_pol not in cands:
            cands = [i_pol] + cands[: self.cfg.top_b - 1]
        if len(cands) <= 1:
            return i_pol
        return self._search(st, run_seed, cands, i_pol, p)

    def _search(self, st, run_seed: str, cands: list[int], i_pol: int, p) -> int:
        t0 = time.time()
        eng = self.eng
        eng.run_save("root")
        root_is_map = st["phase"] == "map"
        root_floor, root_act = int(st.get("total_floor", 0)), int(st.get("act_index", 0))
        scores = np.zeros((len(cands), self.cfg.worlds))
        leaves, where = [], []
        wseeds = [zlib.crc32(f"{run_seed}|{root_floor}|{st['phase']}|{w}".encode()) & 0x7FFFFFFF
                  for w in range(self.cfg.worlds)]
        jobs = [(ci, w) for w in range(self.cfg.worlds) for ci in range(len(cands))]
        if self.cfg.batched:
            outs = self._rollouts_batched(jobs, cands, wseeds, root_is_map, root_floor, root_act)
        else:
            outs = [self._rollout(cands[ci], wseeds[w], root_is_map, root_floor, root_act) for ci, w in jobs]
        for (ci, w), (val, leaf) in zip(jobs, outs):
            if leaf is None:
                scores[ci, w] = val
            else:
                leaves.append(self.mp.encoder.encode(leaf))
                where.append((ci, w))
        if leaves:
            pw, pf = self.value(leaves)
            for (ci, w), a, b in zip(where, pw, pf):
                scores[ci, w] = a + self.cfg.floor_w * b
        q = scores.mean(1) + self.cfg.prior_w * np.log(np.maximum(p[cands], 1e-6))
        ip = cands.index(i_pol)
        best = int(np.argmax(q))
        choice = i_pol
        if best != ip:
            d = scores[best] - scores[ip]
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            if d.mean() > self.cfg.margin and d.mean() > self.cfg.z * se:
                choice = cands[best]
        eng.run_load("root")
        if self.records is not None:
            self.records.append({"obs": self.record_encoder.encode(st), "phase": st["phase"], "cands": cands,
                                 "q": scores.mean(1), "se": scores.std(1, ddof=1) / np.sqrt(scores.shape[1]),
                                 "pol": i_pol, "choice": choice, "probs": p[cands], "net": self._net_controlled(st),
                                 "acts": [st["actions"][c] for c in cands]})
        self.searched += 1
        self.overrides += int(choice != i_pol)
        rec = self.by_phase.setdefault(st["phase"], [0, 0])
        rec[0] += 1
        rec[1] += int(choice != i_pol)
        self.secs += time.time() - t0
        return choice


def _play(args):
    seeds, cfg, search, macro = args
    macro = Path(macro)
    from combat import Combat

    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(macro)
    out = []
    with Combat() as eng:
        ms = MacroSearch(eng, cp, mp, Cycle5OnnxMacroPolicy(macro), RunValue(Path(cfg["value"]) if cfg.get("value") else VALUE),
                         MacroSearchConfig(**cfg)) if search else None
        for s in seeds:
            st = eng.run_reset(s)
            mp.reset_episode()
            s0, o0, t0 = (ms.searched, ms.overrides, ms.secs) if ms else (0, 0, 0.0)
            for _ in range(5000):
                ph = st["phase"]
                if ph in ("victory", "game_over", "stopped"):
                    break
                if ph == "combat":
                    c = st["combat"]
                    if not c.get("actions"):
                        break
                    st = eng.run_step(cp.act(c))
                    continue
                if not st.get("actions"):
                    break
                st = eng.run_step(ms.act(st, s) if ms else mp.act(st))
            won = st.get("phase") == "victory"
            act = int(st.get("act_index", 0))
            out.append({"seed": s, "victory": won, "a1": won or act >= 1, "a2": won or act >= 2,
                        "floor": int(st.get("total_floor", 0)), "deck": len(st.get("deck", [])),
                        "relics": len(st.get("relics", [])),
                        "searched": (ms.searched - s0) if ms else 0, "overrides": (ms.overrides - o0) if ms else 0,
                        "search_secs": (ms.secs - t0) if ms else 0.0,
                        "by_phase": dict(ms.by_phase) if ms else {}})
    return out


def _report(res: dict, n: int, prefix: str, cfg: dict) -> dict:
    ref = next(iter(res))
    rep = {"n": n, "prefix": prefix, "config": cfg, "reference": ref, "arms": {}}
    for arm, eps in res.items():
        row = {m: float(np.mean([e[m] for e in eps])) for m in ("a1", "a2", "victory", "floor", "deck", "relics")}
        if arm.startswith("search"):
            row["searched_per_run"] = float(np.mean([e["searched"] for e in eps]))
            row["overrides_per_run"] = float(np.mean([e["overrides"] for e in eps]))
            row["search_secs_per_run"] = float(np.mean([e["search_secs"] for e in eps]))
        if arm != ref:
            for m in ("a1", "a2", "victory", "floor"):
                row[f"{m}_vs_pure"] = _paired_ci(np.array([float(a[m]) - float(b[m]) for a, b in zip(eps, res[ref])]))
        rep["arms"][arm] = row
        print(arm, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("_vs_pure")}, flush=True)
        for m in ("a1", "a2", "victory", "floor"):
            c = row.get(f"{m}_vs_pure")
            if c:
                print(f"   d{m} = {c['mean']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]", flush=True)
    return rep


def _merge(paths: list[Path], out: Path) -> None:
    """Combine shard outputs (same prefix / config / arms) into one report over all seeds."""
    parts = [json.loads(p.read_text()) for p in paths]
    cfg, prefix = parts[0]["config"], parts[0]["prefix"]
    arms = list(parts[0]["episodes"])
    for q in parts[1:]:
        if q["config"] != cfg or q["prefix"] != prefix or list(q["episodes"]) != arms:
            raise SystemExit("shards differ in config / prefix / arms")
    key = lambda e: int(e["seed"][len(prefix):])
    res = {arm: sorted((e for q in parts for e in q["episodes"][arm]), key=key) for arm in arms}
    seeds = [e["seed"] for e in res[arms[0]]]
    if len(set(seeds)) != len(seeds) or seeds != [f"{prefix}{i}" for i in range(len(seeds))]:
        raise SystemExit("shards do not cover seeds 0..n-1 exactly once")
    rep = _report(res, len(seeds), prefix, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**rep, "episodes": res}, indent=1, default=float) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--prefix", default="S11MS")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--top-b", type=int, default=3)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.90)
    ap.add_argument("--floor-w", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--z", type=float, default=1.5)
    ap.add_argument("--sequential", action="store_true", help="one rollout at a time (pre-batching reference path)")
    ap.add_argument("--json-features", action="store_true", help="batched, but combat inputs encoded in Python from JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["pure", "search"],
                    help="pure | search | pure:<macro pkg dir> | search:<macro pkg dir>[@<value.pt>][#key=val,...]; the first arm is the reference")
    ap.add_argument("--shard", default=None, help="i/k: play only seeds i, i+k, i+2k, ... (merge shards with --merge)")
    ap.add_argument("--test-seeds", action="store_true", help="play the locked 100 Stage 6 test seeds (ignores --n/--prefix)")
    ap.add_argument("--merge", nargs="+", type=Path, default=None, help="merge shard outputs into --out and exit")
    args = ap.parse_args()
    if args.merge:
        _merge(args.merge, args.out)
        return
    cfg = asdict(MacroSearchConfig(args.top_b, args.worlds, args.horizon, args.conf, args.floor_w, 0.0, args.margin, args.z,
                                   batched=not args.sequential, fast_features=not args.json_features))
    seeds = [f"{args.prefix}{i}" for i in range(args.n)]
    if args.test_seeds:
        from ..stage6.protocol import load_stage6_seeds

        seeds = list(load_stage6_seeds()["test"])
        args.prefix = "stage6-test"
    if args.shard:
        si, sk = (int(x) for x in args.shard.split("/"))
        seeds = seeds[si::sk]
    res = {}
    for arm in args.arms:
        kind, _, pkg = arm.partition(":")
        pkg, _, over = pkg.partition("#")
        pkg, _, value = pkg.partition("@")
        search = kind == "search"
        acfg = {**cfg, "value": value} if value else dict(cfg)
        for kv in filter(None, over.split(",")):  # per-arm config overrides, e.g. #floor_w=0.3,horizon=8
            k, _, v = kv.partition("=")
            acfg[k] = type(MacroSearchConfig.__dataclass_fields__[k].default)(v)
        t0 = time.time()
        chunks = [seeds[k::args.workers] for k in range(args.workers) if seeds[k::args.workers]]
        with ProcessPoolExecutor(args.workers) as ex:
            eps = [e for part in ex.map(_play, [(ch, acfg, search, pkg or str(MACRO)) for ch in chunks]) for e in part]
        by = {e["seed"]: e for e in eps}
        res[arm] = [by[s] for s in seeds]
        print(f"{arm}: {time.time() - t0:.0f}s", flush=True)
    rep = _report(res, len(seeds), args.prefix, cfg)
    if args.shard:
        rep["shard"] = args.shard
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**rep, "episodes": res}, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
