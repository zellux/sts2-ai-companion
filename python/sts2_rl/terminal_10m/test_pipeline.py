"""Worker packing must preserve every trajectory and update."""

from copy import deepcopy
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .curriculum import MULTI_HEAD, milestone_weights
from .learning import MultiHeadTrainingBatch, update_multihead
from .model import RunTransformer
from .observation import RunEncoder
from .rollout_pool import ParallelCurriculumPool, _pack_observations, _unpack_observations
from .test_p0 import examples


class PipelineTests(unittest.TestCase):
    def assert_rows(self, expected, actual):
        for left, right in zip(expected, actual, strict=True):
            self.assertEqual(list(left), list(right))
            for name, group in left.items():
                other = right[name]
                np.testing.assert_array_equal(group.features, other.features, strict=True)
                for a, b in zip(group.ids, other.ids, strict=True):
                    np.testing.assert_array_equal(a, b, strict=True)

    def test_wire_format(self):
        for p0 in (False, True):
            encoder = RunEncoder(p0=p0)
            inputs = list(map(encoder.encode, examples()))
            for n in (0, 1, 5, 6, 22):
                rows = [inputs[i % len(inputs)] for i in range(n)]
                wire = pickle.loads(pickle.dumps(_pack_observations(rows)))
                self.assert_rows(rows, _unpack_observations(wire))

    def test_pool_and_ppo(self):
        device = torch.device("cpu")
        torch.manual_seed(87)
        model = RunTransformer(
            RunEncoder(), width=32, layers=1, heads=4, num_value_heads=5, value_logits=True
        )
        seeds = [f"F5PACK{i}" for i in range(15)]
        targets = dict.fromkeys(seeds, MULTI_HEAD)
        with ParallelCurriculumPool(2, 6, max_steps=7) as pool:

            def rollout(packed):
                torch.manual_seed(29)
                return pool.collect(seeds, targets, model, device, packed=packed)

            original, prog = rollout(False)
            packed, progress = rollout(True)
        self.assertEqual(prog, progress)
        for left, right in zip(original, packed, strict=True):
            self.assertEqual(left.choices, right.choices)
            self.assertEqual(left.rewards, right.rewards)
            self.assertEqual(left.bootstrap_values, right.bootstrap_values)
            self.assert_rows(left.observations, right.observations)
        for critic, stop in [(False, False), (False, True), (True, False)]:

            def update(episodes):
                data = MultiHeadTrainingBatch.build(episodes, progress, num_heads=5)
                torch.manual_seed(952)
                student = deepcopy(model)
                optimizer = torch.optim.AdamW(student.parameters(), lr=5e-6)
                with patch(__package__ + ".learning.probe_kl", return_value=1.0 if stop else 0.0):
                    result = update_multihead(
                        student,
                        optimizer,
                        data,
                        device,
                        head_weights=milestone_weights([]),
                        batch_size=16,
                        epochs=2,
                        kl_interval=2,
                        critic_only=critic,
                    )
                self.assertEqual(result["early_stop"], stop)
                self.assertEqual(result["optimizer_steps"], 2 if stop else 14)
                return result, student.state_dict(), optimizer.state_dict()["state"], torch.get_rng_state()

            with self.subTest(critic=critic, stop=stop):
                torch.testing.assert_close(update(original), update(packed), atol=0, rtol=0)
