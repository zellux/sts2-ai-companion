"""Collect It-12 targets using the frozen It-11 teacher and full student observations.

PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it12_search_data --out experiments/it12_data/search_v1
"""
from ..protocol import ROOT
from .it11_macro_search import MacroSearch, strip_swaps
from .it11_search_data import main
from .it12_potions import PotionEncoder, potion_reward, student_controls


class PotionSearch(MacroSearch):
    swap_potions = True

    def __init__(self, *args):
        super().__init__(*args)
        self.record_encoder = PotionEncoder()

    @staticmethod
    def _net_controlled(st):
        return student_controls(st)

    def act(self, st, run_seed):
        acts = st["actions"]
        swaps = [i for i, a in enumerate(acts) if a["type"] == "swap_potion"]
        if not swaps and not potion_reward(st):
            return super().act(st, run_seed)
        if len(acts) > self.record_encoder.max_actions:
            raise ValueError(f"Cannot encode {len(acts)} actions")
        ref_state = strip_swaps(st)
        ref = self.mp.act(ref_state)
        if not swaps:
            # Retain both claim and skip even on confident or heuristic screens.
            return self.act_cands(st, run_seed, ref, list(range(len(acts))))
        # Keep ordinary top-B alternatives on mixed screens alongside every swap.
        extra = []
        if len(ref_state["actions"]) > 1:
            p = self._policy_probs(ref_state)
            if p.max() < self.cfg.conf:
                extra = [int(i) for i in (-p).argsort()[:self.cfg.top_b] if p[i] > 1e-4]
        return self.act_cands(st, run_seed, ref, extra + swaps)


if __name__ == "__main__":
    main(PotionSearch, "S12SA", ROOT / "experiments" / "it11_macro_package")
