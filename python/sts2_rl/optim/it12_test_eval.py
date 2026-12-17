"""Checks for paired full-run metrics and terminal handling."""
from types import SimpleNamespace
import unittest

from .it12_boss_eval import advance, outcome
from .it12_paired_report import counts, summarize
from ..terminal_10m.env import Transition


class PairedTest(unittest.TestCase):
    def test_shared_limit(self):
        class Fake:
            current = Transition(dict(phase="map", actions=[{}]), 0, False, None)
            progress = SimpleNamespace(cleared=12)

            def step(self, action):
                self.current = Transition(self.current.state, 0, False, "step_limit")
                return self.current

        env = Fake()
        advance({"seed": env}, None, None, None, prefix=True)
        self.assertEqual(outcome(env), dict(victory=False, cleared=12, truncation="step_limit"))

    def test_discordant_pairs(self):
        rows = [dict(baseline=dict(victory=False), search=dict(victory=True)) for _ in range(3)]
        rows.append(dict(baseline=dict(victory=True), search=dict(victory=True)))
        self.assertEqual(counts(rows), dict(games=4, baseline=1, search=4, gained=3, lost=0,
                                           mcnemar_exact_two_sided=0.25))

    def test_guards(self):
        report = dict(sha256="hash", worlds=4, device="gpu",
                      games=[dict(seed="a", search_log=[], baseline=False, search=True)])
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize([report, report])
        with self.assertRaisesRegex(ValueError, "unexplained"):
            summarize([report])
