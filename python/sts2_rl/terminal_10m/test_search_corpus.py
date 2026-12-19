import unittest

from combat import Combat
from .search_corpus import HALF, choose, split_seed
from .search_index import restore_ids


class CorpusTests(unittest.TestCase):
    def test_confirmation(self):
        base = [[1, 20, 1]] * HALF
        better = [[1, 22, 1]] * HALF
        weaker = [[1, 19, 1]] * HALF
        expensive = [[1, 40, 0]] * HALF
        self.assertEqual(choose([base * 2, better * 2], 0), (1, True))
        self.assertEqual(choose([base * 2, better + weaker], 0), (1, False))
        self.assertEqual(choose([base * 2, weaker + better], 0), (0, False))
        self.assertEqual(choose([base * 2, expensive * 2], 0), (1, False))
        self.assertEqual(choose([base * 2, base * 2], 1), (1, False))

    def test_split_and_ids(self):
        seeds = [split_seed(i) for i in range(1200)]
        self.assertEqual(len(set(seed for _, seed in seeds)), 1200)
        self.assertEqual(sum(s == "train" for s, _ in seeds), 960)
        row = restore_ids({"state": {"_card_instances": {"12": 3}}})
        self.assertEqual(row["state"]["_card_instances"][12], 3)

    def test_branch_matches_real_play(self):
        with Combat() as engine:
            state = engine.run_reset("QCORPUS0")
            while state["phase"] != "combat":
                state = engine.run_step(0)
            branch, = engine.search_init([0], worlds=1, source="run", perfect=True)
            for i in range(2):
                if i:
                    branch, = engine.search_step([0])
                real = engine.run_step(0)
                self.assertEqual(branch.pop("relic_display"), real["relic_display"])
                for c in (branch, real["combat"]):
                    c.pop("snapshot_id")
                self.assertEqual(branch, real["combat"])
