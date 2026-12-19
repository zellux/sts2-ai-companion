"""Simulator and encoding checks for the five follow-up probes."""
from collections import defaultdict
import unittest

import torch

from . import combo_audit as audit
from .mechanics_benchmark import RunEncoder, RunTransformer, evaluate, legal_actions


def chosen(decision):
    index, = decision.targets
    action = legal_actions(decision.state)[index]
    return decision.state["combat"]["hand"][action["slot"]]["kind"]


class ComboTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Builds both orders and verifies every expected damage value in the bridge.
        cls.cases = list(audit.panel())

    def test_balanced_grid(self):
        by_name = {check.name: check for check in audit.CHECKS}
        rows = defaultdict(list)
        for case in self.cases:
            rows[case.name, case.group].append(case)
            check = by_name[case.name]
            if case.metric == "switch":
                self.assertEqual(chosen(case.a), check.payoff)
                self.assertEqual(chosen(case.b), check.payoff)
                self.assertEqual(case.a.targets, case.b.targets)
                for d, damage in ((case.a, check.inactive), (case.b, check.active)):
                    self.assertEqual(len(legal_actions(d.state)), 3)
                    hp = audit.enemy_hp(d.state["combat"])
                    if case.group == "finish":
                        self.assertEqual(hp, max(damage))
                    else:
                        self.assertGreater(hp, max(damage))
                self.assertLess(*check.inactive)
                self.assertGreater(*check.active)
            else:
                self.assertEqual(chosen(case.a), check.setup)
                self.assertEqual(chosen(case.b), check.payoff)
                self.assertGreater(audit.enemy_hp(case.b.state["combat"]), 0)
                hp = audit.enemy_hp(case.a.state["combat"])
                if case.group == "open":
                    self.assertGreater(hp, check.ordered)
                else:
                    self.assertLess(check.reverse, hp)
                    self.assertLessEqual(hp, check.ordered)
        self.assertEqual(len(rows), 25)
        for cells in rows.values():
            self.assertEqual(len(cells), 8)
            for a, b in zip(cells[::2], cells[1::2], strict=True):
                self.assertNotEqual(a.a.targets, b.a.targets)

    def test_both_encoders(self):
        for f6 in (False, True):
            enc = RunEncoder(f6=f6)
            with torch.random.fork_rng():
                model = RunTransformer(enc, width=32, layers=1).eval()
                results = evaluate(model, enc, self.cases)
            self.assertEqual(sum(row["n"] for row in results.values()), 200)
            for c in self.cases:
                if c.metric == "sequence" and f6:
                    a, b = enc.encode(c.a.state), enc.encode(c.b.state)
                    self.assertEqual(a["action"].ids[-1][1-c.a.targets[0]], b["action"].ids[-1][0])
