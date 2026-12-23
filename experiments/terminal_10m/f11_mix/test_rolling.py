"""Run with PYTHONPATH=python and unittest discovery in this directory."""
import unittest
from rolling import compare


class RollingTest(unittest.TestCase):
    def test_stale_and_changed(self):
        base = dict(trace="same", actions=[(0, "shop", 1), (0, "map", 2), (1, "map", 0)])
        later = dict(trace="same", actions=[(0, "shop", 0), (0, "map", 1), (1, "map", 0)])
        self.assertEqual(compare(base, later), dict(changed=1, phases={"shop": [1, 1], "map": [1, 2]}))
        self.assertEqual(compare(later, later), dict(changed=0, phases={"shop": [0, 1], "map": [0, 2]}))

    def test_reject_unpaired(self):
        base = dict(trace="same", actions=[(0, "map", 1)])
        for row in [dict(base, trace="other"), dict(base, actions=[]),
                    dict(base, actions=[(1, "map", 1)])]:
            with self.assertRaises(ValueError):
                compare(base, row)
