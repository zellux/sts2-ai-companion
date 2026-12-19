import json
import unittest
from collections import Counter

from audit_coach_inputs import conversions, decisions


class TraceChecks(unittest.TestCase):
    def test_existing_copies_only(self):
        before = Counter({("Strike", False): 4, ("Strike", True): 1})
        self.assertEqual(conversions(before, Counter({("Strike", True): 5})), 4)
        self.assertEqual(conversions(before, before + Counter({("Strike", True): 5})), 0)
        self.assertEqual(conversions(before, Counter({("Defend", True): 5})), 0)
        after = Counter({("Strike", False): 3, ("Strike", True): 2})
        self.assertEqual(conversions(before, after), 1)

    def test_never_pair_across_frames(self):
        data = [{"snapshot": {"floor": 1}}, {"inputs": {"old": True}},
                {"snapshot": {"floor": 2}}, {"indices": [0]},
                {"snapshot": {"floor": 3}}, {"phase": "shop", "inputs": {"new": True}},
                {"indices": [3, 1]}, {"indices": [1]}]
        lines = [json.dumps(r) + "\n" for r in data] + ['{"snap']
        self.assertEqual(list(decisions(lines)), [({"floor": 3}, "shop", {"new": True}, [3, 1])])
