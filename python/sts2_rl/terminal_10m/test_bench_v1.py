import unittest

from .bench_label import arms, estimate
from .bench_select import GROUPS, panel
from .bench_v1 import CAPS, category, seed_for
from .env import TrainingSeeds


class BenchmarkTests(unittest.TestCase):
    def test_split(self):
        for prefix in ("qb1Full", "QB1POOL000"):
            with self.assertRaisesRegex(ValueError, "reserved"):
                TrainingSeeds(prefix=prefix, unbounded=True)
        self.assertEqual(len({seed_for(i) for i in range(1100)}), 1100)
        self.assertEqual("".join(map(panel, range(10))), "DDDDDDEEFF")
        self.assertEqual([sum(CAPS[k] for k in group) for group in GROUPS.values()],
                         [2000, 2000, 1000])

    def test_entry(self):
        s = dict(phase="combat", act_index=2, combat=dict(room="Boss"))
        self.assertIsNone(category(s, "combat"))
        self.assertEqual(category(s, "map"), "boss3")

    def test_draft(self):
        actions = [dict(type="skip_reward", reward_index=0, reward_kind="card"),
                   dict(type="pick_card", reward_index=1),
                   dict(type="skip_reward", reward_index=1, reward_kind="card")]
        self.assertEqual(arms("draft", dict(phase="reward", actions=actions), [.6,.3,.1]), [1,2])

    def test_distinct_removals(self):
        actions = [dict(type="select_card", card=dict(kind=k)) for k in ("A","A","B")]
        self.assertEqual(arms("remove", dict(phase="select", actions=actions), [.6,.3,.1]), [0,2])

    def test_paired(self):
        self.assertEqual(estimate([0,1]*8, True)["paired_p"], 2/256)
        self.assertEqual(estimate([0,1]*8, True)["status"], "second")
        self.assertEqual(estimate([1,1]*8, True)["status"], "unresolved")
        self.assertEqual(estimate([0,1,1,0]*4, True)["delta"], 0)
        self.assertEqual(estimate([1,None], True), {"status":"truncated"})
        self.assertLess(estimate([1]*8, False)["wilson95"][0], .7)
        self.assertNotIn("rate", estimate([0,None], False))
