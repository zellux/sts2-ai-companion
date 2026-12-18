"""Exact padding and transfer parity for dense and ragged F5 input groups."""

import os
import unittest

import numpy as np
import torch

from .benchmark_batch import reference_collate
from .observation import Tokens, collate


class BatchTests(unittest.TestCase):
    def test_parity(self):
        device = torch.device(os.environ.get("STS2_TERMINAL_TEST_DEVICE", "cpu"))
        rng = np.random.default_rng(910)

        def group(length, width, vocab_count):
            # Include strided input and 32-bit source IDs.
            features = rng.standard_normal((length, width * 2), dtype=np.float32)[:, ::2]
            ids = tuple(rng.integers(0, 91, length, dtype=np.int32) for _ in range(vocab_count))
            return Tokens(features, ids)

        for sizes in ([0], [1], [3, 3], [0, 0], [9, 0, 1, 2, 6], [2, 51, 3]):
            observations = [
                dict(
                    run=group(1, 16, 0), relic=group(n, 0, 1), hand=group(n, 5, 1), action=group(n + 1, 7, 3)
                )
                for n in sizes
            ]
            expected = reference_collate(observations, device)
            actual = collate(observations, device)
            for name, old in expected.items():
                new = actual[name]
                with self.subTest(sizes=sizes, group=name):
                    torch.testing.assert_close(
                        (new.features, new.mask, new.ids),
                        (old.features, old.mask, old.ids),
                        atol=0,
                        rtol=0,
                    )

    def test_inconsistent_id_channels(self):
        for size in [1, 2]:
            observations = [
                {"hand": Tokens(np.zeros((1, 2)), (np.ones(1),))},
                {"hand": Tokens(np.zeros((size, 2)))},
            ]
            with self.assertRaises(ValueError):
                collate(observations, torch.device("cpu"))
