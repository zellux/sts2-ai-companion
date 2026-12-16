import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .train_boss import load_pool, partition


class PoolTests(unittest.TestCase):
    def test_partition_visits_every_entry_once(self):
        seeds = [f"S6TR{i}" for i in range(55)]
        groups = partition(seeds, 4, 4096)
        self.assertEqual(groups, partition(seeds, 4, 4096))
        self.assertCountEqual([s for group in groups for s in group], seeds)
        self.assertEqual(list(map(len, groups)), [14, 14, 14, 13])
        with self.assertRaises(ValueError):
            partition(seeds, 56, 1)

    def test_pool_checks_seeds_and_provenance(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            def write(start, seed):
                shard = {
                    "summary": {"start": start, "runs": 1, "entries": 1,
                                "max_steps": 2500, "checkpoint_sha256": "hash"},
                    "episodes": [{"seed": seed}],
                    "entries": {seed: {"prefix": [1, 0], "state": {}}},
                }
                (directory / f"{start}.json").write_text(json.dumps(shard))

            write(9, "S6TR9")
            write(10, "S6TR10")
            entries, limit, cursor = load_pool(directory, "hash")
            self.assertEqual((list(entries), limit, cursor), (["S6TR9", "S6TR10"], 2500, 11))
            self.assertEqual(entries["S6TR9"].prefix, (1, 0))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                load_pool(directory, "wrong")
            write(12, "S6TR12")
            with self.assertRaisesRegex(ValueError, "contiguous"):
                load_pool(directory, "hash")
            write(11, "S6DEV0")
            with self.assertRaisesRegex(ValueError, "training seeds"):
                load_pool(directory, "hash")
