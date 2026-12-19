import unittest

from .critic_cases import aggregate
from .critic_review import features, shortlist


class CriticTests(unittest.TestCase):
    @staticmethod
    def case(n):
        live = dict(status="scored", actor="A", candidate="B", probability=.05,
                    actor_values=[.2]*5, candidate_values=[.1]*4+[.4], depth=1)
        worlds = [live]*n + [dict(status="same")]*(8-n)
        return dict(worlds=worlds, delta=aggregate(worlds))

    def test_matched_worlds(self):
        row = self.case(6)
        result = features(row)
        self.assertAlmostEqual(result["delta_pp"], 15.)
        self.assertEqual(result["favors"], 6)
        self.assertFalse(result["root_change"])
        self.assertIsNone(aggregate([dict(status="terminal"), row["worlds"][0]]))
        self.assertIsNone(features(self.case(0)))

    def test_blind_selection(self):
        rows = [dict(features(self.case(n)), mode="turn", base=n, source=source, scored=True)
                for n, source in [(8,"train"),(7,"controls"),(5,"controls"),(6,"controls")]]
        self.assertEqual([r["base"] for r in shortlist(rows)["turn"]], [7,6])

    def test_inconsistent_score(self):
        row = self.case(8)
        row["delta"][-1] = 0
        with self.assertRaises(ValueError):
            features(row)
