import json
from types import SimpleNamespace
import unittest

from .it16_adaptive import adjust, configure, validate_parent


class AdaptiveTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {}
        configure(self.cfg)
        self.rows = []
        self.opt = SimpleNamespace(param_groups=[dict(lr=self.cfg["learning_rate"])])

    def step(self, used, kl):
        m = dict(transitions=100, optimized_transitions=used, policy_kl=kl)
        adjust(self.opt, self.cfg, self.rows, m)
        self.rows.append(m)
        return m["next_lr"]

    def test_window_and_resume(self):
        for i in range(4):
            self.assertEqual(self.step(25, .011), 4e-6)
        self.rows = json.loads(json.dumps(self.rows))
        self.assertAlmostEqual(self.step(95, .002), 3.4e-6)
        self.assertEqual(self.rows[-1]["lr_pending"], 0)
        self.opt.param_groups[0]["lr"] = 5e-6
        with self.assertRaises(ValueError):
            self.step(25, .011)

    def test_emergency_and_bounds(self):
        self.step(30, .01)
        self.assertAlmostEqual(self.step(30, .016), 3.2e-6)
        self.assertEqual(self.rows[-1]["lr_pending"], 0)
        for _ in range(10):
            self.step(20, .02)
        self.assertEqual(self.rows[-1]["next_lr"], 1e-6)
        for _ in range(120):
            self.step(100, .005)
        self.assertEqual(self.rows[-1]["next_lr"], 8e-6)

    def test_boundaries(self):
        for usage, kl, factor in [(40,.01,.95), (70,.015,1), (95,.007,1), (95,.006,1.1)]:
            before = self.opt.param_groups[0]["lr"]
            for _ in range(5):
                self.step(usage, kl)
            self.assertAlmostEqual(self.rows[-1]["next_lr"], before * factor, places=14)

    def test_reject_wrong_parent(self):
        with self.assertRaises(ValueError):
            validate_parent(0, 0, {"arm": "F6"}, self.cfg)
