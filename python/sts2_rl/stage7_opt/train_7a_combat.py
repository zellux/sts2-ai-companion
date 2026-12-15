"""Optimization 7A: Multi-Act Combat RL Fine-Tuning (Act 1 Overgrowth + Act 2 Hive + Act 3 Glory).

Warm-starts directly from Stage 4 Champion `SetCandidateActorCritic` (344K params, hp_penalty s2)
with:
  1. Real-run harvested Act 2/3 combat states (from disjoint training seeds) mixed with realistic
     Ironclad archetype scaling decks so Act 2/3 Elites & Bosses sit in a learnable win-rate band.
  2. Critic-only warmup (first 12 updates freeze actor/encoder) so Act 2/3 value-scale shift
     never shocks the converged Act 1 policy.
  3. Gentle fine-tuning LR (7e-5 -> 1e-5), low entropy (0.005 -> 0.001), tight KL (0.015), and
     bounded damage-progress shaping on losses ([-1.0, -0.70]) vs HP-preserving wins ([+0.65, +1.0]).
  4. 100% drop-in compatible with `stage2_protocol.json` and the C# Avalonia Desktop Overlay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from combat import Combat
from ..eval import save_json
from ..protocol import CONTRACTS_DIR, ROOT
from ..stage2.encoder import Stage2Encoder
from ..stage2.env import OBS_KEYS
from ..stage2.model import SetCandidateActorCritic
from ..stage2.protocol import Stage2Protocol, load_stage2_protocol, sample_act1_loadout
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from .eval_stage6 import Stage5OnnxMacroPolicy

STAGE7A_SEEDS_PATH = CONTRACTS_DIR / "stage7a_combat_seeds.json"

# Coherent STS2 Ironclad archetype cores (every card verified in stage2_protocol.json)
IRONCLAD_ARCHETYPES: dict[str, list[str]] = {
    "strength": [
        "Inflame", "DemonForm", "TwinStrike", "SwordBoomerang", "Whirlwind",
        "PommelStrike", "BattleTrance", "ShrugItOff", "Uppercut", "FlameBarrier",
    ],
    "block": [
        "Barricade", "Impervious", "BodySlam", "ShrugItOff", "FlameBarrier",
        "TrueGrit", "SecondWind", "Armaments", "Juggernaut", "BattleTrance",
    ],
    "exhaust": [
        "Corruption", "FeelNoPain", "DarkEmbrace", "BurningPact", "TrueGrit",
        "SecondWind", "FiendFire", "ShrugItOff", "Offering", "PommelStrike",
    ],
    "tempo": [
        "Bludgeon", "Uppercut", "Offering", "Bloodletting", "BattleTrance",
        "PommelStrike", "Headbutt", "IronWave", "FlameBarrier", "Impervious",
    ],
}


def _load_multiact_catalog() -> dict[str, dict[str, list[str]]]:
    with Combat() as c:
        cat = c.list_catalog()
    by_act: dict[str, dict[str, list[str]]] = {
        "OVERGROWTH": {"Monster": [], "Elite": [], "Boss": []},
        "HIVE": {"Monster": [], "Elite": [], "Boss": []},
        "GLORY": {"Monster": [], "Elite": [], "Boss": []},
    }
    for e in cat["all_act_encounters"]:
        if e["supported"] and e["act"] in by_act and e["room"] in by_act[e["act"]]:
            by_act[e["act"]][e["room"]].append(e["id"])
    return by_act


def sample_multiact_loadout(
    protocol: Stage2Protocol,
    act: str,
    room: str,
    encounter: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Sample realistic Ironclad loadouts scaled for Act 1, Act 2 (Hive), or Act 3 (Glory)."""
    if act == "OVERGROWTH":
        lo = sample_act1_loadout(protocol, encounter, rng)
        lo["max_energy"] = 3
        return lo

    common = protocol.cards_by_rarity["Common"]
    uncommon = protocol.cards_by_rarity["Uncommon"]
    rare = protocol.cards_by_rarity["Rare"] + protocol.cards_by_rarity["Ancient"]

    def pick_random(upg_prob: float, uncommon_w: float, rare_w: float) -> str:
        r = rng.random()
        if r < (1.0 - uncommon_w - rare_w):
            ck = rng.choice(common)
        elif r < (1.0 - rare_w):
            ck = rng.choice(uncommon)
        else:
            ck = rng.choice(rare)
        return ck + "+" if rng.random() < upg_prob else ck

    arch_name = rng.choice(list(IRONCLAD_ARCHETYPES.keys()))
    arch_pool = [c for c in IRONCLAD_ARCHETYPES[arch_name] if c in protocol.card_to_idx]

    deck = ["StrikeIronclad"] * 5 + ["DefendIronclad"] * 4 + ["Bash"]

    if act == "HIVE":
        n_remove = rng.choices([1, 2, 3], weights=[0.35, 0.45, 0.20])[0]
        n_core = rng.randint(5, 7) if room != "Monster" else rng.randint(4, 6)
        n_extra = rng.randint(3, 6)
        upg_prob = 0.45 if room != "Monster" else 0.30
        bash_upg = 0.70
        n_extra_relics = rng.randint(3, 6)
        n_potions = rng.choices([1, 2, 3], weights=[0.30, 0.45, 0.25])[0]
        max_energy = 4 if (room == "Boss" or rng.random() < 0.65) else 3
        max_hp = rng.choice([80, 85, 90])
        hp = rng.randint(58, max_hp) if room != "Monster" else rng.randint(48, max_hp)
        uncommon_w, rare_w = 0.40, 0.20
    else:  # GLORY (Act 3)
        n_remove = rng.choices([2, 3, 4], weights=[0.35, 0.45, 0.20])[0]
        n_core = rng.randint(7, 10) if room != "Monster" else rng.randint(5, 8)
        n_extra = rng.randint(4, 7)
        upg_prob = 0.60 if room != "Monster" else 0.45
        bash_upg = 0.85
        n_extra_relics = rng.randint(5, 8)
        n_potions = rng.choices([1, 2, 3], weights=[0.20, 0.45, 0.35])[0]
        max_energy = 4 if (room != "Monster" or rng.random() < 0.85) else 3
        max_hp = rng.choice([85, 90, 100])
        hp = rng.randint(68, max_hp) if room != "Monster" else rng.randint(58, max_hp)
        uncommon_w, rare_w = 0.42, 0.28

    deck = deck[n_remove:]
    if rng.random() < bash_upg:
        deck[-1] = "Bash+"
    for _ in range(n_core):
        ck = rng.choice(arch_pool)
        deck.append(ck + "+" if rng.random() < upg_prob else ck)
    for _ in range(n_extra):
        deck.append(pick_random(upg_prob * 0.7, uncommon_w, rare_w))

    relics = ["BurningBlood"] + rng.sample(list(protocol.extra_relics), min(n_extra_relics, len(protocol.extra_relics)))
    potions = rng.sample(list(protocol.usable_potions), min(n_potions, len(protocol.usable_potions)))
    return {
        "hp": min(hp, max_hp),
        "max_hp": max_hp,
        "max_energy": max_energy,
        "deck": deck,
        "relics": relics,
        "potions": potions,
    }


def harvest_real_multiact_combats(
    protocol: Stage2Protocol,
    valid_encounters: set[str],
    n_runs: int = 80,
    num_workers: int = 6,
) -> list[dict[str, Any]]:
    """Harvest real Act 2 / Act 3 combat start states from disjoint training seeds (S7AHARV_*)."""
    valid_cards = set(protocol.card_to_idx.keys())
    valid_relics = set(protocol.relic_to_idx.keys())
    valid_potions = set(protocol.potion_to_idx.keys())
    seeds = [f"S7AHARV{i}" for i in range(n_runs)]
    buckets = [seeds[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[str]) -> list[dict[str, Any]]:
        cp = Stage2OnnxCombatPolicy(
            package_dir=ROOT / "experiments" / "stage4_combat_package",
            conserve_potions=True,
        )
        mp = Stage5OnnxMacroPolicy()
        found: list[dict[str, Any]] = []
        with Combat() as eng:
            for s in chunk:
                st = eng.run_reset(s)
                mp.reset_episode()
                seen_combat = None
                same_sig = 0
                last_sig = None
                for _ in range(1800):
                    ph = st["phase"]
                    if ph in ("victory", "game_over", "stopped"):
                        break
                    if ph == "combat":
                        c = st["combat"]
                        fkey = (int(st["act_index"]), int(st["total_floor"]), c.get("encounter"))
                        if int(st["act_index"]) >= 1 and fkey != seen_combat:
                            seen_combat = fkey
                            raw_deck = st.get("deck", [])
                            deck = []
                            for card in raw_deck:
                                kind = card.get("kind") if isinstance(card, dict) else str(card)
                                upg = int(card.get("upgraded", 0)) if isinstance(card, dict) else 0
                                if kind in valid_cards:
                                    deck.append(f"{kind}+" if upg > 0 else kind)
                            relics = [r for r in c.get("relics", []) if r in valid_relics]
                            potions = [
                                p["kind"] for p in c.get("potions", []) if p.get("kind") in valid_potions
                            ]
                            if deck and c.get("encounter") in valid_encounters:
                                found.append(
                                    {
                                        "act": "HIVE" if int(st["act_index"]) == 1 else "GLORY",
                                        "room": c.get("room", "Monster"),
                                        "encounter": c["encounter"],
                                        "hp": max(1, int(c["player"]["hp"])),
                                        "max_hp": max(10, min(200, int(c["player"]["max_hp"]))),
                                        "max_energy": max(1, min(10, int(c.get("max_energy", 3)))),
                                        "deck": deck[:50],
                                        "relics": relics,
                                        "potions": potions,
                                    }
                                )
                        a = cp.act(c)
                    else:
                        seen_combat = None
                        sig = (ph, int(st["total_floor"]), len(st.get("actions", [])))
                        if sig == last_sig:
                            same_sig += 1
                            if same_sig > 25:
                                break
                        else:
                            last_sig = sig
                            same_sig = 0
                        a = mp.act(st)
                    st = eng.run_step(a)
        return found

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(worker, buckets):
            out.extend(res)
    return out


def load_or_build_7a_seeds(path: Path = STAGE7A_SEEDS_PATH) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    protocol = load_stage2_protocol()
    by_act = _load_multiact_catalog()

    def build_split(start_seed: int, per_act_counts: dict[str, tuple[int, int, int]]) -> list[dict[str, Any]]:
        cases: list[dict[str, Any]] = []
        s = start_seed
        for act, (n_m, n_e, n_b) in per_act_counts.items():
            for room, count in (("Monster", n_m), ("Elite", n_e), ("Boss", n_b)):
                pool = by_act[act][room]
                for i in range(count):
                    enc = pool[i % len(pool)]
                    rng = random.Random(s * 7919 + 41)
                    lo = sample_multiact_loadout(protocol, act, room, enc, rng)
                    cases.append({"seed": s, "act": act, "room": room, "encounter": enc, **lo})
                    s += 1
        return cases

    payload = {
        "protocol_version": "combat-v1",
        "stage": "stage7a-multiact-combat-v2",
        "by_act": by_act,
        "dev": build_split(71000, {"OVERGROWTH": (20, 20, 20), "HIVE": (40, 30, 30), "GLORY": (30, 25, 25)}),
        "test": build_split(72000, {"OVERGROWTH": (40, 30, 30), "HIVE": (40, 30, 30), "GLORY": (40, 30, 30)}),
    }
    save_json(payload, path)
    return payload


class MultiActCombatWorkerEnv:
    """Single-worker Multi-Act combat env (25% Act 1 anchor + 45% Act 2 Hive + 30% Act 3 Glory)."""

    def __init__(
        self,
        protocol: Stage2Protocol,
        by_act: dict[str, dict[str, list[str]]],
        harvested_pool: list[dict[str, Any]],
        *,
        hp_penalty_coef: float = 0.35,
        loss_dmg_shaping: float = 0.30,
        seed_offset: int = 0,
    ):
        self.protocol = protocol
        self.by_act = by_act
        self.harvested_pool = harvested_pool
        self.hp_penalty_coef = hp_penalty_coef
        self.loss_dmg_shaping = loss_dmg_shaping
        self.encoder = Stage2Encoder(protocol)
        self.engine = Combat()
        self.rng = random.Random(700001 + seed_offset * 9973)
        self.raw_state: dict[str, Any] = {}
        self.start_hp = 80
        self.start_enemy_hp = 1
        self.steps = 0

    def close(self) -> None:
        self.engine.__exit__(None, None, None)

    def _sample_case(self) -> dict[str, Any]:
        # 20% real harvested Act 2/3 combat states directly from real runs!
        if self.harvested_pool and self.rng.random() < 0.20:
            base = self.rng.choice(self.harvested_pool)
            return {"seed": self.rng.randint(100000, 999999), **base}

        act = self.rng.choices(["OVERGROWTH", "HIVE", "GLORY"], weights=[0.28, 0.42, 0.30])[0]
        room = self.rng.choices(["Monster", "Elite", "Boss"], weights=[0.45, 0.30, 0.25])[0]
        enc = self.rng.choice(self.by_act[act][room])
        lo = sample_multiact_loadout(self.protocol, act, room, enc, self.rng)
        return {"seed": self.rng.randint(100000, 999999), "act": act, "room": room, "encounter": enc, **lo}

    def _safe_encode(self, st: dict[str, Any]) -> dict[str, np.ndarray]:
        if len(st.get("enemies", [])) > self.protocol.max_enemies:
            st = dict(st, enemies=st["enemies"][: self.protocol.max_enemies])
        if len(st.get("hand", [])) > self.protocol.max_hand:
            st = dict(st, hand=st["hand"][: self.protocol.max_hand])
        if len(st.get("actions", [])) > self.protocol.max_actions:
            st = dict(st, actions=st["actions"][: self.protocol.max_actions])
        return self.encoder.encode(st, validate=False)

    def reset(self, case: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
        for _ in range(16):
            c = case or self._sample_case()
            st = self.engine.reset(
                seed=c["seed"],
                encounter=c["encounter"],
                hp=c["hp"],
                max_hp=c["max_hp"],
                max_energy=c.get("max_energy", 3),
                deck=c["deck"],
                relics=c["relics"],
                potions=c["potions"],
            )
            if st["status"] in ("play", "decision") and st.get("actions"):
                self.raw_state = st
                self.start_hp = int(st["player"]["hp"])
                self.start_enemy_hp = max(1, sum(max(1, int(e["max_hp"])) for e in st.get("enemies", [])))
                self.steps = 0
                return self._safe_encode(st)
        raise RuntimeError("Failed to reset multi-act combat env.")

    def step(self, action_idx: int):
        acts = self.raw_state.get("actions", [])
        idx = min(int(action_idx), max(0, len(acts) - 1))
        st = self.engine.step(idx)
        self.raw_state = st
        self.steps += 1
        status = st["status"]

        if status == "won":
            hp = int(st["player"]["hp"])
            max_hp = max(1, int(st["player"]["max_hp"]))
            hp_loss = max(0, self.start_hp - hp)
            rew = 1.0 - self.hp_penalty_coef * (float(hp_loss) / float(max_hp))
            return self._safe_encode(st), rew, True, False, {"won": True, "hp_loss": hp_loss}
        if status == "lost":
            rem_hp = sum(max(0, int(e["hp"])) for e in st.get("enemies", []))
            dmg_frac = float(np.clip(1.0 - rem_hp / float(self.start_enemy_hp), 0.0, 1.0))
            rew = -1.0 + self.loss_dmg_shaping * dmg_frac
            return self._safe_encode(st), rew, True, False, {"won": False}
        if status == "unsupported" or self.steps >= 250 or not st.get("actions"):
            return self._safe_encode(st), 0.0, False, True, {"won": False, "truncated": True}
        return self._safe_encode(st), 0.0, False, False, {}


class VectorMultiActCombatEnv:
    def __init__(
        self,
        num_envs: int,
        protocol: Stage2Protocol,
        by_act: dict[str, Any],
        harvested_pool: list[dict[str, Any]],
        seed: int = 0,
    ):
        self.num_envs = num_envs
        self.envs = [
            MultiActCombatWorkerEnv(protocol, by_act, harvested_pool, seed_offset=seed * 41 + i)
            for i in range(num_envs)
        ]
        self.pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self) -> dict[str, np.ndarray]:
        res = list(self.pool.map(lambda e: e.reset(), self.envs))
        return {k: np.stack([r[k] for r in res], axis=0) for k in OBS_KEYS}

    def step(self, actions: np.ndarray):
        def _one(pair):
            env, a = pair
            obs, rew, term, trunc, info = env.step(int(a))
            if term or trunc:
                final_obs = obs
                next_obs = env.reset()
                return next_obs, final_obs, rew, term, trunc, info
            return obs, None, rew, term, trunc, info

        outs = list(self.pool.map(_one, zip(self.envs, actions)))
        batch_obs = {k: np.stack([o[0][k] for o in outs], axis=0) for k in OBS_KEYS}
        final_obs = [o[1] for o in outs]
        rews = np.array([o[2] for o in outs], dtype=np.float32)
        terms = np.array([o[3] for o in outs], dtype=bool)
        truncs = np.array([o[4] for o in outs], dtype=bool)
        infos = [o[5] for o in outs]
        return batch_obs, final_obs, rews, terms, truncs, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.pool.shutdown(wait=True)


def eval_multiact_cases(
    model: SetCandidateActorCritic,
    cases: list[dict[str, Any]],
    protocol: Stage2Protocol,
    num_workers: int = 6,
) -> dict[str, Any]:
    model.eval()
    buckets = [cases[i::num_workers] for i in range(num_workers)]

    def worker(chunk: list[dict[str, Any]]):
        enc = Stage2Encoder(protocol)
        out = []
        with Combat() as eng:
            for c in chunk:
                st = eng.reset(
                    seed=c["seed"],
                    encounter=c["encounter"],
                    hp=c["hp"],
                    max_hp=c["max_hp"],
                    max_energy=c.get("max_energy", 3),
                    deck=c["deck"],
                    relics=c["relics"],
                    potions=c["potions"],
                )
                start_hp = int(st["player"]["hp"])
                for _ in range(250):
                    if st["status"] not in ("play", "decision") or not st.get("actions"):
                        break
                    s_enc = st
                    if len(st.get("enemies", [])) > protocol.max_enemies:
                        s_enc = dict(s_enc, enemies=st["enemies"][: protocol.max_enemies])
                    if len(st.get("hand", [])) > protocol.max_hand:
                        s_enc = dict(s_enc, hand=st["hand"][: protocol.max_hand])
                    if len(st.get("actions", [])) > protocol.max_actions:
                        s_enc = dict(s_enc, actions=st["actions"][: protocol.max_actions])
                    obs = enc.encode(s_enc, validate=False)
                    with torch.no_grad():
                        args = [torch.from_numpy(obs[k]).unsqueeze(0) for k in OBS_KEYS]
                        logits, _ = model(*args)
                        a = int(torch.argmax(logits[0]).item())
                    st = eng.step(min(a, len(st["actions"]) - 1))
                won = st["status"] == "won"
                hp_loss = max(0, start_hp - int(st["player"]["hp"]))
                out.append({"seed": c["seed"], "act": c["act"], "room": c["room"], "won": won, "hp_loss": hp_loss})
        return out

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(worker, buckets):
            rows.extend(res)

    by_act: dict[str, dict[str, float]] = {}
    for act in ("OVERGROWTH", "HIVE", "GLORY"):
        sub = [r for r in rows if r["act"] == act]
        wins = [r for r in sub if r["won"]]
        by_act[act] = {
            "n": len(sub),
            "win_rate": len(wins) / max(1, len(sub)),
            "avg_hp_loss_on_win": float(np.mean([r["hp_loss"] for r in wins])) if wins else 0.0,
        }
    all_wins = [r for r in rows if r["won"]]
    return {
        "win_rate": len(all_wins) / max(1, len(rows)),
        "avg_hp_loss_on_win": float(np.mean([r["hp_loss"] for r in all_wins])) if all_wins else 0.0,
        "by_act": by_act,
        "rows": rows,
    }


def train_7a(
    *,
    seed: int = 0,
    total_timesteps: int = 450000,
    num_envs: int = 8,
    num_steps: int = 256,
    critic_warmup_updates: int = 12,
    lr: float = 7.0e-5,
    ent_start: float = 0.005,
    ent_end: float = 0.001,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.15,
    vf_coef: float = 0.5,
    target_kl: float = 0.015,
    eval_every: int = 20,
    init_ckpt: Path = ROOT / "experiments" / "stage2_ppo_hp_penalty" / "seed_2" / "best.pt",
) -> dict[str, Any]:
    protocol = load_stage2_protocol()
    seeds_doc = load_or_build_7a_seeds()
    by_act = seeds_doc["by_act"]
    dev_cases = seeds_doc["dev"]

    valid_encounters = {
        enc_id for act_rooms in by_act.values() for pool in act_rooms.values() for enc_id in pool
    }
    harvested = harvest_real_multiact_combats(protocol, valid_encounters, n_runs=80, num_workers=6)
    print(f"[7A s={seed}] harvested {len(harvested)} real Act 2/3 combat states from disjoint train runs")

    out_dir = ROOT / "experiments" / "stage7a_multiact_combat" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = Stage2Encoder(protocol)
    spec = enc.tensor_spec()

    ckpt_in = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    cfg_in = ckpt_in.get("config", {})
    model = SetCandidateActorCritic(
        spec,
        state_hidden=int(cfg_in.get("state_hidden", 256)),
        cand_hidden=int(cfg_in.get("cand_hidden", 96)),
    )
    model.load_state_dict(ckpt_in["model_state_dict"])

    init_dev = eval_multiact_cases(model, dev_cases, protocol)
    print(
        f"[7A s={seed}] warm-start init dev: ALL={init_dev['win_rate']*100:5.1f}% "
        f"(A1={init_dev['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
        f"A2={init_dev['by_act']['HIVE']['win_rate']*100:5.1f}% "
        f"A3={init_dev['by_act']['GLORY']['win_rate']*100:5.1f}%) "
        f"hpL={init_dev['avg_hp_loss_on_win']:4.1f}"
    )

    config = {
        "stage": "stage7a-multiact-combat-v2",
        "seed": seed,
        "init_ckpt": str(init_ckpt.relative_to(ROOT)),
        "harvested_states": len(harvested),
        "total_timesteps": total_timesteps,
        "critic_warmup_updates": critic_warmup_updates,
        "num_envs": num_envs,
        "num_steps": num_steps,
        "lr": lr,
        "ent_start": ent_start,
        "ent_end": ent_end,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_coef": clip_coef,
        "vf_coef": vf_coef,
        "target_kl": target_kl,
        "state_hidden": int(cfg_in.get("state_hidden", 256)),
        "cand_hidden": int(cfg_in.get("cand_hidden", 96)),
    }

    def save_ckpt(path: Path, dev_rep: dict[str, Any], step: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "spec": spec,
                "model_arch": {
                    "spec": spec,
                    "card_emb_dim": 24,
                    "relic_emb_dim": 16,
                    "potion_emb_dim": 16,
                    "state_hidden": int(cfg_in.get("state_hidden", 256)),
                    "cand_hidden": int(cfg_in.get("cand_hidden", 96)),
                },
                "config": config,
                "dev_metrics": {k: v for k, v in dev_rep.items() if k != "rows"},
                "step": step,
            },
            path,
        )

    best_score = (init_dev["win_rate"], -init_dev["avg_hp_loss_on_win"])
    save_ckpt(out_dir / "best.pt", init_dev, 0)

    critic_params = list(model.value_head.parameters())
    opt_critic = torch.optim.Adam(critic_params, lr=3e-4, eps=1e-5)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    batch_size = num_envs * num_steps
    num_updates = max(1, total_timesteps // batch_size)
    minibatch_size = batch_size // 8

    vec = VectorMultiActCombatEnv(num_envs, protocol, by_act, harvested, seed=seed)
    obs = vec.reset()
    history = [
        {
            "update": 0,
            "step": 0,
            "dev_win_rate": init_dev["win_rate"],
            "dev_by_act": init_dev["by_act"],
        }
    ]

    t0 = time.perf_counter()
    global_step = 0
    try:
        for upd in range(1, num_updates + 1):
            in_critic_warmup = upd <= critic_warmup_updates
            joint_frac = 1.0 - max(0, upd - critic_warmup_updates - 1) / max(1, num_updates - critic_warmup_updates)
            cur_lr = max(1.0e-5, lr * joint_frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            cur_ent = ent_end + (ent_start - ent_end) * joint_frac

            buf_obs = {
                k: np.zeros((num_steps, num_envs) + obs[k].shape[1:], dtype=obs[k].dtype)
                for k in OBS_KEYS
            }
            buf_acts = np.zeros((num_steps, num_envs), dtype=np.int64)
            buf_logps = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_rews = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_terms = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_truncs = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_trunc_vals = np.zeros((num_steps, num_envs), dtype=np.float32)
            buf_vals = np.zeros((num_steps, num_envs), dtype=np.float32)

            model.eval()
            for t in range(num_steps):
                for k in OBS_KEYS:
                    buf_obs[k][t] = obs[k]
                with torch.no_grad():
                    args = [torch.from_numpy(obs[k]) for k in OBS_KEYS]
                    logits, vals = model(*args)
                    dist = torch.distributions.Categorical(logits=logits)
                    acts = dist.sample()
                    logps = dist.log_prob(acts)
                act_np = acts.numpy()
                buf_acts[t] = act_np
                buf_logps[t] = logps.numpy()
                buf_vals[t] = vals.numpy()

                next_obs, final_obs, rews, terms, truncs, _ = vec.step(act_np)
                buf_rews[t] = rews
                buf_terms[t] = terms.astype(np.float32)
                buf_truncs[t] = truncs.astype(np.float32)
                if truncs.any():
                    for ei in np.flatnonzero(truncs):
                        fo = final_obs[ei]
                        with torch.no_grad():
                            f_args = [torch.from_numpy(fo[k]).unsqueeze(0) for k in OBS_KEYS]
                            _, fv = model(*f_args)
                            buf_trunc_vals[t, ei] = float(fv[0].item())
                obs = next_obs
                global_step += num_envs

            with torch.no_grad():
                l_args = [torch.from_numpy(obs[k]) for k in OBS_KEYS]
                _, next_val = model(*l_args)
                next_val_np = next_val.numpy()

            adv = np.zeros_like(buf_rews)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(num_steps)):
                term = buf_terms[t]
                trunc = buf_truncs[t]
                done = np.maximum(term, trunc)
                raw_nv = next_val_np if t == num_steps - 1 else buf_vals[t + 1]
                boot_v = np.where(trunc > 0.5, buf_trunc_vals[t], np.where(term > 0.5, 0.0, raw_nv))
                delta = buf_rews[t] + gamma * boot_v - buf_vals[t]
                last_gae = delta + gamma * gae_lambda * (1.0 - done) * last_gae
                adv[t] = last_gae
            returns = adv + buf_vals

            b_obs = {k: torch.from_numpy(buf_obs[k].reshape((batch_size,) + buf_obs[k].shape[2:])) for k in OBS_KEYS}
            b_acts = torch.from_numpy(buf_acts.reshape(-1))
            b_logps = torch.from_numpy(buf_logps.reshape(-1))
            b_adv = torch.from_numpy(adv.reshape(-1))
            b_rets = torch.from_numpy(returns.reshape(-1))
            b_vals = torch.from_numpy(buf_vals.reshape(-1))

            model.train()
            b_inds = np.arange(batch_size)
            approx_kl = 0.0
            ent_val = 0.0
            for _epoch in range(4):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = b_inds[start : start + minibatch_size]
                    mb_args = [b_obs[k][mb] for k in OBS_KEYS]
                    new_logits, new_val = model(*mb_args)

                    if in_critic_warmup:
                        v_loss = 0.5 * ((new_val - b_rets[mb]) ** 2).mean()
                        opt_critic.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, 0.5)
                        opt_critic.step()
                        continue

                    dist = torch.distributions.Categorical(logits=new_logits)
                    new_lp = dist.log_prob(b_acts[mb])
                    entropy = dist.entropy().mean()

                    logratio = new_lp - b_logps[mb]
                    ratio = torch.exp(logratio)
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    v_clipped = b_vals[mb] + torch.clamp(new_val - b_vals[mb], -clip_coef, clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_rets[mb]) ** 2, (v_clipped - b_rets[mb]) ** 2).mean()

                    loss = pg_loss + vf_coef * v_loss - cur_ent * entropy
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    ent_val = float(entropy.item())
                if not in_critic_warmup and approx_kl > 1.5 * target_kl:
                    break

            y_var = float(np.var(returns))
            ev = 1.0 - float(np.var(returns - buf_vals)) / (y_var + 1e-8) if y_var > 1e-8 else 0.0

            if upd % eval_every == 0 or upd == num_updates:
                dev_rep = eval_multiact_cases(model, dev_cases, protocol)
                sps = global_step / max(1e-6, time.perf_counter() - t0)
                score = (dev_rep["win_rate"], -dev_rep["avg_hp_loss_on_win"])
                tag = ""
                if score > best_score:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", dev_rep, global_step)
                    tag = " *BEST*"
                print(
                    f"[7A s={seed}] upd={upd:3d}/{num_updates} step={global_step:6d} sps={sps:4.0f} "
                    f"| dev ALL={dev_rep['win_rate']*100:5.1f}% "
                    f"(A1={dev_rep['by_act']['OVERGROWTH']['win_rate']*100:5.1f}% "
                    f"A2={dev_rep['by_act']['HIVE']['win_rate']*100:5.1f}% "
                    f"A3={dev_rep['by_act']['GLORY']['win_rate']*100:5.1f}%) "
                    f"hpL={dev_rep['avg_hp_loss_on_win']:4.1f} | kl={approx_kl:.4f} ent={ent_val:.3f} ev={ev:.2f}{tag}"
                )
                history.append(
                    {
                        "update": upd,
                        "step": global_step,
                        "sps": sps,
                        "dev_win_rate": dev_rep["win_rate"],
                        "dev_by_act": dev_rep["by_act"],
                        "approx_kl": approx_kl,
                        "entropy": ent_val,
                        "explained_var": ev,
                    }
                )
    finally:
        vec.close()

    final_dev = eval_multiact_cases(model, dev_cases, protocol)
    save_ckpt(out_dir / "last.pt", final_dev, global_step)
    summary = {
        "config": config,
        "best_dev_win_rate": best_score[0],
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }
    save_json(summary, out_dir / "train_summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=450000)
    ap.add_argument("--eval-every", type=int, default=20)
    args = ap.parse_args()
    train_7a(seed=args.seed, total_timesteps=args.timesteps, eval_every=args.eval_every)


if __name__ == "__main__":
    main()
