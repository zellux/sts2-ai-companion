"""Run with python -m unittest sts2_rl.optim.it12_test_distill."""
import unittest
from unittest.mock import patch

from .it12_boss_search import paired_wins, search
from .it12_boss_distill import compare, validate


class DistillTest(unittest.TestCase):
    def test_shared_worlds(self):
        self.assertEqual(paired_wins(["won", "lost", "won", "lost"], 2), [2, 0])
        for status in ("unsupported", None, "play"):
            self.assertIsNone(paired_wins(["won", status], 1))
        with self.assertRaises(ValueError):
            paired_wins(["lost"], 1)

    def test_terminal_branch_survives_padding(self):
        class Engine:
            def search_init(self, candidates, **kwargs):
                self.fair = kwargs["source"] == "run" and not kwargs["perfect"]
                return [{"status": "won"}, {"status": "play", "actions": [1, 2]}]

            def search_step(self, actions):
                self.actions = actions
                return [None, {"status": "lost"}]

        engine = Engine()
        with patch(search.__module__ + ".predict", return_value=[[0.2, 0.8]]):
            result = search([(engine, {}, [0, 1], 123)], 1, None, None, None)
        self.assertTrue(engine.fair)
        self.assertEqual(engine.actions, [None, 1])
        self.assertEqual(result, [[1, 0]])

    def test_splits(self):
        def data(seed):
            return dict(checkpoint="x", budget=1, worlds=2, rows=[],
                        baseline={seed: False}, teacher={seed: True})
        validate(data("a"), data("b"), "x")
        with self.assertRaises(ValueError):
            validate(data("a"), data("a"), "x")
        with self.assertRaises(ValueError):
            validate(data("a"), data("b"), "other")

    def test_matched(self):
        self.assertEqual(compare(dict(a=True, b=False), dict(a=False, b=True)),
                         dict(wins=1, gained=1, lost=1))
