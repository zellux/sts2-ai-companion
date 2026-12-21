import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from . import it16_adaptive, it17_dual_gae


class VictoryTraceTest(unittest.TestCase):
    def test_constant_trace(self):
        mixed, metrics = it17_dual_gae.mix_victory(np.ones(3), np.ones(3), 0.25)
        np.testing.assert_array_equal(mixed, np.zeros(3))
        self.assertEqual(metrics["victory_sign_disagreement"], 0)

    def test_fork_completes_pending_window(self):
        saved = dict(gamma=0.996, gae_lambda=0.95, size=512, first_offset=0, input_version=3)
        it16_adaptive.configure(saved)
        cfg = dict(saved, first_offset=2048)
        it17_dual_gae.configure(cfg)
        opt = SimpleNamespace(param_groups=[dict(lr=5e-6)])
        rows = [dict(round=i, lr_pending=i, next_lr=5e-6, sample_usage=0.3, policy_kl=0.01)
                for i in range(1, 5)]
        with TemporaryDirectory() as d:
            initial = Path(d) / "tier-004.pt"
            initial.with_name("state.json").write_text(json.dumps(dict(batches=rows)))
            history = it17_dual_gae.controller_history(initial, 2048, 4, saved, cfg, opt)
            for bad in (dict(saved, arm="F7"), dict(saved, input_version=2), dict(saved, size=256)):
                with self.assertRaises(ValueError):
                    it17_dual_gae.controller_history(initial, 2048, 4, bad, cfg, opt)
            metrics = dict(transitions=100, optimized_transitions=100, policy_kl=0.01)
            it16_adaptive.adjust(opt, cfg, history, metrics)
            self.assertAlmostEqual(metrics["next_lr"], 5e-6 * 0.85, places=14)
            self.assertEqual(metrics["lr_pending"], 0)
