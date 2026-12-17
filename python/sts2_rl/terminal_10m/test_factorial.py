"""Run with PYTHONPATH=python .venv/bin/python -m unittest sts2_rl.terminal_10m.test_factorial."""
import unittest

import numpy as np

from combat import Combat
from .factorial import ARMS
from .factorial_report import benchmarks, summarize


class FactorialTest(unittest.TestCase):
    def test_bounded_benchmarks(self):
        values = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]])
        result = benchmarks(values, np.array([[0, 1, 2, 3]]))
        self.assertAlmostEqual(result["relative_failure"]["expected"], 2 / 3)
        self.assertAlmostEqual(result["odds"]["expected"], .75)
        self.assertAlmostEqual(result["odds"]["gap"], 0.)

    def test_deck_snapshot(self):
        with Combat() as engine:
            s = engine.run_reset("F5GAMEPAIR0")
            with self.assertRaisesRegex(ValueError, "requires map"):
                engine.run_deck_probe([{"id": "CINDER"}])
            for _ in range(20):
                if s["phase"] == "map":
                    break
                s = engine.run_step(0)
            self.assertEqual(s["phase"], "map")
            engine.run_save()
            for bad in [{"id": "NO_SUCH_CARD"}, {"id": "EVIL_EYE", "index": 999}]:
                with self.assertRaises(ValueError):
                    engine.run_deck_probe([{"id": "CINDER"}, bad])
            self.assertEqual(engine.run_deck_probe([])["deck"], s["deck"])
            self.assertEqual(engine.run_load(), s)
            updated = engine.run_deck_probe([{"id": "CINDER", "index": 0}, {"id": "EVIL_EYE"}])
            self.assertEqual(updated["deck"][0]["kind"], "Cinder")
            self.assertEqual(updated["deck"][-1]["kind"], "EvilEye")
            self.assertEqual(updated["deck"][1:-1], s["deck"][1:])
            self.assertEqual(engine.run_load(), s)

    def test_bootstrap_and_truncated_block(self):
        def block(wins):
            return {arm: dict(win=win, floor=20 + 28 * win, passes=[], cinder=0, eye=0,
                              sequence=0, together=0, truncation=None)
                    for arm, win in zip(ARMS, wins, strict=True)}
        games = dict(a=block([0, 0, 0, 1]), b=block([1, 0, 0, 0]), bad=block([0, 1, 1, 0]))
        data = dict(checkpoint="test", mode="replace", skipped=[], games=games)
        games["bad"]["eye"]["truncation"] = "unsupported"
        report = summarize(data)
        self.assertEqual(report["blocks"], 2)
        self.assertEqual(report["capped"]["interaction"], 0.)
        self.assertEqual(report["dropped"], ["bad"])
        self.assertEqual(report["wins"]["interaction"]["ci95"], [1., 1.])
        self.assertEqual(report["wins"]["both_vs_base"]["mean"], 0.)
        del games["b"]["eye"]
        with self.assertRaises(ValueError):
            summarize(data)
