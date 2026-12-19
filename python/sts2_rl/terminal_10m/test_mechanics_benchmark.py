import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import mechanics_benchmark as bench
from .env import legal_actions
from .model import RunTransformer
from .observation import RunEncoder


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = bench.panel()

    def test_pairs(self):
        self.assertEqual(len(self.cases), 284)
        for case in self.cases:
            for d in (case.a, case.b):
                actions = legal_actions(d.state)
                self.assertTrue(all(0 <= i < len(actions) for i in d.targets))
                if case.metric == "flip":
                    self.assertIn(actions[d.targets[0]]["preview"]["damage"], (6, 9))
                    self.assertEqual(actions[1-d.targets[0]]["preview"]["block"], 5)
                if case.group == "draft":
                    self.assertEqual(actions[-1]["type"], "skip_reward")
                    self.assertEqual(actions[d.targets[0]]["card"]["kind"], case.name.split("_")[1])
            if case.group == "draft":
                self.assertEqual(legal_actions(case.a.state), legal_actions(case.b.state))
            if case.metric == "sequence":
                for step, kind in zip((case.a, case.b), case.name.split("_"), strict=True):
                    act = legal_actions(step.state)[step.targets[0]]
                    self.assertEqual(step.state["combat"]["hand"][act["slot"]]["kind"], kind)

    def test_visibility(self):
        case = next(c for c in self.cases if c.name == "kusarigama_single_bonus")
        for f6 in (False, True):
            enc = RunEncoder(f6=f6)
            a, b = enc.encode(case.a.state), enc.encode(case.b.state)
            changed = [k for k in a if not np.array_equal(a[k].features, b[k].features)]
            self.assertEqual(changed, ["relic"] if f6 else [])
            for k in a:
                for x, y in zip(a[k].ids, b[k].ids, strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_end_is_not_defend(self):
        case = next(c for c in self.cases if c.metric == "flip" and c.a.targets == (0,))
        row = bench.score(case, [0.1, 0.2, 0.7], [0.8, 0.1, 0.1])
        self.assertEqual(row["greedy_flip"], 0)
        self.assertEqual(row["accuracy"], 0.5)
        self.assertEqual(row["correct_mass"], 0.5)
        case = next(c for c in self.cases if c.metric == "sequence")
        self.assertAlmostEqual(bench.score(case, [0.4, 0.4, 0.2], [0.7, 0.3])["p_complete"], 0.28)

    def test_checkpoint_layouts(self):
        with tempfile.TemporaryDirectory() as root, torch.random.fork_rng():
            path = Path(root) / "test.pt"
            for f6, heads in ((False, 1), (False, 5), (True, 5)):
                model = RunTransformer(RunEncoder(f6=f6), num_value_heads=heads)
                torch.save(dict(format_version=1, model=model.state_dict()), path)
                stage = bench.snapshot(path, self.cases)
                self.assertEqual(stage["relic_display"], f6)
                self.assertEqual(stage["value_heads"], heads)
                results = stage["results"]
                self.assertEqual(sum(r["n"] for r in results.values()), len(self.cases))
                self.assertIn("draft.Inflame_TwinStrike", results)
                self.assertIn("synergy.Inflame_TwinStrike", results)
                if not f6:
                    self.assertAlmostEqual(results["relic.kusarigama_single_bonus"]["delta"], 0, places=6)
