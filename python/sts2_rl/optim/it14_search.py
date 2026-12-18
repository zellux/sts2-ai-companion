"""Online exploration with a swap-aware policy at the root and in rollout branches."""
import hashlib
import random

import numpy as np

from .it11_macro_search import MacroSearch
from .it11_search_data import main
from .it12_potions import PotionPolicy, potion_reward, student_controls
from .it13_explore import alternatives, AUDIT, MIX


class CurrentPolicy(PotionPolicy):
    native_swaps = True


class OnlineSearch(MacroSearch):
    policy_cls = CurrentPolicy
    swap_potions = True
    track_timeouts = True
    _net_controlled = staticmethod(student_controls)

    @staticmethod
    def metadata(package):
        return dict(online=True, uniform_mix=MIX, audit=AUDIT,
                    parent_sha256=hashlib.sha256((package / "model.onnx").read_bytes()).hexdigest())

    def act(self, st, run_seed):
        if not student_controls(st):
            return self.mp.act(st)
        if getattr(self, "seed", None) != run_seed:
            self.seed = run_seed
            self.rng = random.Random(run_seed)
        p = self._policy_probs(st)
        ref = int(np.argmax(p))
        bad = self.mp.guard.mask(st)
        swaps = [i for i, a in enumerate(st["actions"]) if a["type"] == "swap_potion"]
        if swaps:
            ordinary = [int(i) for i in np.argsort(-p) if i not in swaps and (bad is None or not bad[i])]
            extra = ordinary[:self.cfg.top_b] + swaps
        elif potion_reward(st):
            extra = list(range(len(p)))
        elif p[ref] >= self.cfg.conf:
            extra = alternatives(st, p, ref, bad, self.rng)[:1] if self.rng.random() < AUDIT else []
        else:
            extra = alternatives(st, p, ref, bad, self.rng)[:self.cfg.top_b - 1]
        cands = [ref] + [i for i in extra if i != ref]
        choice = self._search(st, run_seed, cands, ref, p) if len(cands) > 1 else ref
        self.mp.guard.observe(st, choice)
        return choice


if __name__ == "__main__":
    main(OnlineSearch, "S14R1-", macro=None)
