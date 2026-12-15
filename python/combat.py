"""Minimal synchronous interface for learning, one persistent engine per worker."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "target" / "release" / ("combat-bridge.exe" if os.name == "nt" else "combat-bridge")


class Combat:
    def __init__(self):
        self.process = subprocess.Popen(
            [str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        )

    def _request(self, **request):
        print(json.dumps(request), file=self.process.stdin, flush=True)
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited: {self.process.wait()}")
        state = json.loads(line)
        if "error" in state:
            raise ValueError(state["error"])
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
    ):
        options = {}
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
        return self._request(op="step", index=index)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()
