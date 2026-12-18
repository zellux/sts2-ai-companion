"""Matched-state macro exploration. Replay the fixed arm, changing labels, never its path.

PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it13_explore \
    --source experiments/it13_data/fixed --out experiments/it13_data/explore
"""
import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ..stage4.protocol import MACRO_OBS_KEYS
from .it11_macro_search import COMBAT, VALUE, MacroSearchConfig, RunValue
from .it11_search_data import write_shard
from .it12_distill import check_complete
from .it12_potions import potion_reward, student_controls
from .it12_search_data import PotionSearch

MIX = 0.5
AUDIT = 0.10


def group_key(i, action):
    # Group only matching visible card attributes. Never collapse map nodes,
    # shop offers, swaps, or choices with different purposes or upgrades.
    if action["type"] == "select_card" and action.get("card"):
        return json.dumps({k: v for k, v in action.items() if k != "index"}, sort_keys=True)
    return i


def alternatives(st, p, ref, bad, rng):
    """Weighted sampling without replacement over groups, excluding the incumbent."""
    groups = {}
    for i, a in enumerate(st["actions"]):
        if bad is None or not bad[i]:
            groups.setdefault(group_key(i, a), []).append(i)
    groups.pop(group_key(ref, st["actions"][ref]), None)
    reps = [rng.choice(g) for g in groups.values()]
    weights = [max(p[i] for i in g) for g in groups.values()]
    order = []
    while reps and len(order) < 2:
        if rng.random() < MIX or not sum(weights):
            j = rng.randrange(len(reps))
        else:
            j = rng.choices(range(len(reps)), weights=weights)[0]
        order.append(reps.pop(j))
        weights.pop(j)
    return order


@dataclass
class Root:
    slot: str
    prior: np.ndarray
    ref: int
    old: list[int]
    new: list[int]
    row: int | None
    flexible: bool


def allocate(roots, rng):
    """Pay for two-way high-confidence audits with pairs of third candidates."""
    budget = sum(len(r.old) for r in roots)
    donors = [r for r in roots if r.flexible and len(r.new) == 3]
    rng.shuffle(donors)
    skipped = [r for r in roots if r.row is None]
    rng.shuffle(skipped)
    spare = budget - sum(len(r.new) for r in roots if r.row is not None)
    for r in skipped:
        if spare < 2 and (rng.random() >= AUDIT or spare + len(donors) < 2):
            r.new = []
            continue
        while spare < 2:
            donors.pop().new.pop()
            spare += 1
        spare -= 2
    # With an odd leftover or no audit opportunity, refill original slots
    # last. Preserve a paired comparison even on all-identical screens.
    for r in roots:
        if not spare:
            break
        if len(r.new) < len(r.old):
            for i in r.old:
                if i not in r.new and spare and len(r.new) < len(r.old):
                    r.new.append(i)
                    spare -= 1
    if spare or sum(len(r.new) for r in roots) != budget:
        raise RuntimeError("Unbalanced candidate allocation")


class Replay(PotionSearch):
    def _search(self, st, run_seed, cands, i_pol, p):
        # Intercept the baseline's search calls. Its recorded action is what
        # reproduces the next real state, even if the new teacher disagrees.
        j = self.cursor
        d = self.data
        self.cursor += 1
        if (j >= len(d["run"]) or d["run"][j] != self.ri or d["pol"][j] != i_pol
                or list(d["cand"][j][d["cand"][j] >= 0]) != cands):
            raise RuntimeError(f"Candidate mismatch on {run_seed} at {j}")
        obs = self.record_encoder.encode(st)
        for key in MACRO_OBS_KEYS:
            if not np.array_equal(obs[key].astype(d[key].dtype), d[key][j]):
                raise RuntimeError(f"{key} mismatch on {run_seed} at {j}")
        flexible = (student_controls(st) and not potion_reward(st)
                    and not any(a["type"] == "swap_potion" for a in st["actions"]))
        new = cands.copy()
        if flexible:
            alt = alternatives(st, p, i_pol, self.mp.guard.mask(st), self.rng)
            if alt:
                new = [i_pol] + alt[:len(cands) - 1]
            else:
                flexible = False
        self.save_root(p, i_pol, cands, new, j, flexible)
        return int(d["choice"][j])

    def save_root(self, p, ref, old, new, row, flexible):
        slot = f"plan{len(self.roots)}"
        self.eng.run_save(slot)
        self.roots.append(Root(slot, p, ref, old, new, row, flexible))

    def act(self, st, run_seed):
        before = self.cursor
        ref = super().act(st, run_seed)
        if before == self.cursor and student_controls(st):
            p = self._policy_probs(st)
            if p.max() >= self.cfg.conf:
                alt = alternatives(st, p, ref, self.mp.guard.mask(st), self.rng)
                if alt:
                    self.save_root(p, ref, [], [ref, alt[0]], None, False)
        return ref

    def relabel(self, seed):
        allocate(self.roots, self.rng)
        stats = Counter()
        self.records = []
        for r in self.roots:
            stats["baseline_candidates"] += len(r.old)
            stats["candidates"] += len(r.new)
            if r.row is None:
                stats["eligible_high_conf"] += 1
            if not r.new:
                continue
            st = self.eng.run_load(r.slot)
            choice = super()._search(st, seed, r.new, r.ref, r.prior)
            if r.row is None:
                stats["audited"] += 1
                stats["audit_overrides"] += int(choice != r.ref)
            if r.flexible:
                stats["novel_actions"] += len(set(r.new) - set(r.old))
                stats["novel_winners"] += int(choice not in r.old and choice != r.ref)
                stats["low_prior_actions"] += sum(1 for i in r.new if r.prior[i] < 1e-4)
            for label, indices in (("old", r.old), ("new", r.new)):
                cards = {a["card"]["kind"] for i in indices if (a := st["actions"][i]).get("card")
                         and a.get("purpose") == "remove"}
                if st["act_index"] == 0 and {"StrikeIronclad", "DefendIronclad"} <= cards:
                    stats[label + "_act1_removal_pairs"] += 1
        return stats


def worker(job):
    from combat import Combat
    from ..stage4.combat_policies import Stage2OnnxCombatPolicy
    from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy

    source, out, k, config = job
    cfg = MacroSearchConfig(**{f.name: config[f.name] for f in fields(MacroSearchConfig)})
    macro = Path(config["macro"])
    cp = Stage2OnnxCombatPolicy(package_dir=COMBAT, conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(macro)
    runs = json.loads((source / f"runs_{k}.json").read_text())
    recs, run_of = [], []
    with Combat() as eng, np.load(source / f"shard_{k}.npz") as d:
        ms = Replay(eng, cp, mp, Cycle5OnnxMacroPolicy(macro), RunValue(Path(cfg.value) if cfg.value else VALUE), cfg)
        ms.data = {key: d[key] for key in (*MACRO_OBS_KEYS, "run", "pol", "cand", "choice")}
        ms.cursor = 0
        for ri, run in enumerate(runs):
            seed = run["seed"]
            ms.ri, ms.roots, ms.rng = ri, [], random.Random("it13:" + seed)
            mp.reset_episode()
            st = eng.run_reset(seed, swap_potions=True)
            start = ms.cursor
            for _ in range(5000):
                if st["phase"] in ("victory", "game_over", "stopped"):
                    break
                if st["phase"] == "combat":
                    if not st["combat"].get("actions"):
                        break
                    i = cp.act(st["combat"])
                elif st.get("actions"):
                    i = ms.act(st, seed)
                else:
                    break
                st = eng.run_step(i)
            if (ms.cursor - start != run["n_dec"] or (st["phase"] == "victory") != run["victory"]
                    or st["total_floor"] != run["floor"] or st["act_index"] != run["act"]):
                raise RuntimeError(f"Trajectory mismatch on {seed}")
            run["coverage"] = dict(ms.relabel(seed))
            run["n_dec"] = len(ms.records)
            recs.extend(ms.records)
            run_of.extend([ri] * len(ms.records))
        if ms.cursor != len(ms.data["run"]):
            raise RuntimeError(f"Incomplete replay of shard {k}")
    return write_shard(out, k, runs, recs, run_of, ms.record_encoder.max_actions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    source, out = args.source, args.out
    check_complete(source)
    config = json.loads((source / "config.json").read_text())
    if config.get("exploration") or config["top_b"] != 3 or not config["conserve_potions"]:
        ap.error("Expected the fixed It-12-style baseline")
    out.mkdir(parents=True, exist_ok=True)
    config.update(exploration={"uniform_mix": MIX, "audit": AUDIT, "source": str(source)})
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        ap.error("Different settings in output directory")
    path.write_text(json.dumps(config))
    indices = range(min(config["shards"], config["n"]))
    jobs = [(source, out, k, config) for k in indices if not (out / f"shard_{k}.npz").exists()]
    with ProcessPoolExecutor(args.workers) as ex:
        for n, (decisions, _) in enumerate(ex.map(worker, jobs), 1):
            print(f"shard {n}/{len(jobs)}: {decisions} labels", flush=True)
    check_complete(out)
    total = Counter()
    for k in indices:
        for run in json.loads((out / f"runs_{k}.json").read_text()):
            total.update(run["coverage"])
    total["rollouts"] = total["candidates"] * config["worlds"]
    (out / "coverage.json").write_text(json.dumps(total, indent=2) + "\n")
    print(total)


if __name__ == "__main__":
    main()
