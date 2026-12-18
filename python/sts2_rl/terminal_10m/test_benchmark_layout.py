"""Check the CPU token packing prototype independently of saved weights."""

import unittest

import numpy as np
import torch

from .benchmark_layout import budget, compact, make_plan
from .model import RunTransformer
from .observation import RunEncoder, Tokens, collate


class LayoutTest(unittest.TestCase):
    def test_budget_includes_short_last_batch(self):
        lengths = np.array([[1, 0, 4], [1, 3, 0], [1, 1, 0]])
        result = budget(lengths, batch_size=2, cap=1)
        self.assertEqual(result["real"], 11)
        self.assertEqual(result["original"], 18)
        self.assertEqual(result["compact"], 11)
        self.assertEqual(result["attention_pairs_compact"], 45)

    def test_forward_and_backward(self):
        torch.manual_seed(7)
        encoder = RunEncoder()
        model = RunTransformer(encoder, width=32, layers=2, heads=4, num_value_heads=5, value_logits=True)
        rng = np.random.default_rng(7)
        observations = []
        for n, relics in [(9, 3), (1, 0), (3, 10), (5, 0), (2, 1)]:
            obs = {}
            for name, (width, vocab) in encoder.groups.items():
                length = {"run": 1, "relic": relics, "action": n}.get(name, 0)
                obs[name] = Tokens(
                    rng.standard_normal((length, width)).astype(np.float32),
                    tuple(np.ones(length, dtype=np.int64) for _ in vocab),
                )
            observations.append(obs)
        batch = collate(observations, torch.device("cpu"))

        def evaluate(forward):
            model.zero_grad(set_to_none=True)
            policy, values = forward(batch)
            indices = batch["action"].mask.sum(1) - 1
            loss = values.square().mean() - policy.log_prob(indices).mean()
            loss.backward()
            grads = {k: p.grad for k, p in model.named_parameters()}
            return policy.probs.detach(), values.detach(), grads

        a = evaluate(model)
        b = evaluate(lambda x: compact(model, x, cap=2))
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
        c = evaluate(lambda x: compact(model, x, plan=make_plan(model, x)))
        torch.testing.assert_close(a, c, atol=3e-5, rtol=3e-5)
