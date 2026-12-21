"""Minimal synchronous interface for learning, one persistent engine per worker."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "target" / "release" / ("combat-bridge.exe" if os.name == "nt" else "combat-bridge")


class Combat:
    def __init__(self, *, trace_run_damage=False):
        self.trace_run_damage = trace_run_damage
        self.process = subprocess.Popen(
            [str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

    def _request(self, **request):
        self.process.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited: {self.process.wait()}")
        state = json.loads(line)
        if "error" in state:
            raise ValueError(state["error"])
        nbin = state.get("bin")
        if nbin:
            # Raw feature rows follow the JSON line (features_init / runs_step fast / combat_features).
            state["_bin"] = self.process.stdout.read(nbin)
        return state

    def list_encounters(self):
        return self._request(op="list_encounters")["encounters"]

    def list_catalog(self):
        return self._request(op="list_catalog")

    def reset(
        self,
        seed,
        encounter=0,
        *,
        hp=80,
        max_hp=None,
        max_energy=None,
        deck=None,
        relics=None,
        potions=None,
        no_relic=False,
        trace_damage=False,
    ):
        self._trace_damage = trace_damage
        options = {"trace_damage": True} if trace_damage else {}
        if max_hp is not None:
            options["max_hp"] = max_hp
        if max_energy is not None:
            options["max_energy"] = max_energy
        if deck is not None:
            options["deck"] = deck
        if relics is not None:
            options["relics"] = relics
        if potions is not None:
            options["potions"] = potions
        return self._request(op="reset", seed=seed, encounter=encounter, hp=hp,
                             no_relic=no_relic, **options)

    def step(self, index):
        """Use an index into the most recent state's actions list."""
        if getattr(self, "_trace_damage", False):
            return self._request(op="step", index=index, trace_damage=True)
        return self._request(op="step", index=index)

    def run_reset(self, seed, *, character="Ironclad", ascension=0, act1="Overgrowth", swap_potions=False):
        """Start a full multi-act run at Neow / Act 1.

        swap_potions: also list "swap_potion" actions (discard a held potion, then claim / buy a potion
        a full belt cannot take), always after every other action, so the other indices are unchanged.
        """
        req = dict(op="run_reset", seed=seed, character=character, ascension=ascension, act1=act1)
        if self.trace_run_damage:
            req["trace_damage"] = True
        if swap_potions:
            req["swap_potions"] = True
        return self._request(**req)

    def run_step(self, index):
        """Apply an accepted action index in the active full run (combat or macro)."""
        return self._request(op="run_step", index=index, trace_damage=self.trace_run_damage)

    def run_save(self, slot="0"):
        """Keep a copy of the current run in a named slot (macro search fork)."""
        return self._request(op="run_save", slot=str(slot))

    def run_load(self, slot="0"):
        """Restore the run saved in `slot` and return its observation."""
        return self._request(op="run_load", slot=str(slot))

    def run_deck_probe(self, edits):
        """Offline map intervention. Each id appends a base card or replaces the supplied index."""
        return self._request(op="run_deck_probe", edits=edits)

    def run_reseed(self, seed):
        """On the map only: re-randomize everything hidden about the future (fair macro search).

        Returns True if applied, False if the run is not on the map.
        """
        return bool(self._request(op="run_reseed", seed=int(seed))["ok"])

    def runs_fork(self, slot="0", n=1):
        """Replace the lockstep rollout branches with `n` copies of the run saved in `slot`."""
        return self._request(op="runs_fork", slot=str(slot), n=int(n))

    def runs_step(self, cmds):
        """Step rollout branches in one request.

        cmds[i] is None (skip; returns None) or {"reseed": seed?, "index": i?}: reseed (map only, like
        run_reseed) then step (like run_step). Returns one observation per branch; "reseed_ok" is set
        when a reseed was requested.
        """
        return self._request(op="runs_step", cmds=list(cmds))["branches"]

    def features_init(self, combat_protocol):
        """Load the Rust combat-feature encoder; returns the bytes per encoded row."""
        return int(self._request(op="features_init", combat_protocol=str(combat_protocol))["row_bytes"])

    def combat_features(self, conserve_potions=False):
        """Encode the active run's combat state in Rust: raw row bytes, or None if not encodable."""
        r = self._request(op="combat_features", conserve_potions=bool(conserve_potions))
        return r.get("_bin") if r["can_encode"] else None

    def runs_step_fast(self, cmds, conserve_potions=False):
        """runs_step where encodable combat states come back as {"phase": "combat", "fast": row,
        "n_actions": n}; returns (branches, raw feature rows)."""
        r = self._request(op="runs_step", cmds=list(cmds), fast={"conserve_potions": bool(conserve_potions)})
        return r["branches"], r.get("_bin", b"")

    def search_init(self, candidates, *, worlds=4, seed_base=1, source="combat", perfect=False):
        """Create determinized Information-Set branches for fair lookahead search.

        perfect=True skips determinization (true draw order and RNG): a diagnostic upper bound only.
        """
        return self._request(
            op="search_init",
            source=source,
            candidates=list(candidates),
            worlds=int(worlds),
            seed_base=int(seed_base),
            perfect=bool(perfect),
        )["branches"]

    def search_step(self, actions):
        """Step all active determinized search branches in one batch."""
        return self._request(op="search_step", actions=list(actions))["branches"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()
