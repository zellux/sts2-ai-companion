"""The diagnostic must not update the policy or use future labels as features."""
import unittest

import torch

from .f6_probe import FIT, HOLDOUT, collect, embeddings, predict
from .model import RunTransformer
from .observation import RunEncoder, collate
from .train_curriculum import run


class ProbeTests(unittest.TestCase):
    def test_action_selection_and_isolation(self):
        encoder = RunEncoder(f6=True)
        rows = collect(encoder, FIT, 10000, 4)
        self.assertGreater(len({len(r.obs["action"].features) for r in rows}), 1)
        self.assertTrue(set(FIT).isdisjoint(HOLDOUT))
        model = RunTransformer(encoder, width=32, heads=4, layers=2, num_value_heads=5,
                               value_logits=True).eval()
        snapshot = {k: v.clone() for k, v in model.state_dict().items()}
        batch = collate([r.obs for r in rows], torch.device("cpu"))
        actual = []
        handle = model.policy_head.register_forward_pre_hook(
            lambda module, args: actual.append(args[0].detach()))
        before = model(batch)
        handle.remove()
        features = embeddings(model, rows, torch.device("cpu"))
        self.assertEqual(set(features), {"block_1", "block_2", "final"})
        expected = actual[0][torch.arange(len(rows)), [r.index for r in rows]]
        torch.testing.assert_close(features["final"], expected, atol=1e-5, rtol=1e-5)
        for x in features.values():
            self.assertFalse(x.requires_grad)
            predict(x, torch.tensor([r.targets for r in rows]), len(rows) // 2)
        after = model(batch)
        self.assertTrue(torch.equal(before[0].logits, after[0].logits))
        self.assertTrue(torch.equal(before[1], after[1]))
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(snapshot[k], v))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(any(m._forward_hooks for m in model.modules()))

    def test_holdout_does_not_affect_fit(self):
        x = torch.arange(15).reshape(5, 3).float().requires_grad_()
        y = torch.arange(20).reshape(5, 4).float()
        pred = predict(x, y, 3)
        self.assertFalse(pred.requires_grad)
        y[3:] = float("nan")
        x = x.detach().clone()
        x[4] = 10000
        self.assertTrue(torch.equal(pred[0], predict(x, y, 3)[0]))

    def test_only_enabled_for_f6(self):
        with self.assertRaisesRegex(ValueError, "probe-every"):
            run(None, 1, probe_every=20)
