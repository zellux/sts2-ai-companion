import io
import json
import os
import unittest

import torch

from . import mechanics_benchmark as bench
from .mechanics_logits import Audit, decompose


class LogitTests(unittest.TestCase):
    def test_bias_and_tie(self):
        self.assertEqual(decompose(-4, -2), dict(sensitivity=1, base_preference=-3, switch_margin=-2))
        self.assertEqual(decompose(-1, 0)["switch_margin"], 0)
        self.assertEqual(decompose(-1, -1)["sensitivity"], 0)

    def test_end_competes(self):
        case = next(c for c in bench.panel() if c.metric == "flip" and c.a.targets == (0,))
        audit = Audit(io.StringIO(), "test")
        z = torch.tensor([[0., 1., -2.], [1., 0., 2.]])
        audit.add(case, z.tolist(), z.softmax(-1).tolist())
        row, = audit.rows
        self.assertTrue(row["pairwise_pass"])
        self.assertFalse(row["global_pass"])
        self.assertEqual(row["b"]["best_other_action"]["type"], "end")
        self.assertEqual(row["b"]["global_margin"], -1)

    @unittest.skipUnless(os.getenv("STS_TACTICAL"), "build with --features tactical")
    def test_v3(self):
        cases = bench.panel(3)
        self.assertEqual(cases[:572], bench.panel(2))
        self.assertEqual(len(cases), 580)
        self.assertNotEqual(cases[-8].a.targets, cases[-4].a.targets)
        stream = io.StringIO()
        encoder = bench.RunEncoder(f6=False)
        model = bench.RunTransformer(encoder).eval()
        results = bench.evaluate(model, encoder, cases[-8:], Audit(stream, "test"))
        order = results["order.PenNib_order"]
        self.assertAlmostEqual(order["display_effect"], 0, places=5)
        self.assertAlmostEqual(order["interaction"], 0, places=5)
        self.assertAlmostEqual(order["preview_effect"], 2 * order["sensitivity"], places=5)
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 16)
        for line in lines:
            actions = json.loads(line)["actions"]
            probs = torch.tensor([a["raw_logit"] for a in actions]).softmax(0)
            torch.testing.assert_close(probs, torch.tensor([a["probability"] for a in actions]))
