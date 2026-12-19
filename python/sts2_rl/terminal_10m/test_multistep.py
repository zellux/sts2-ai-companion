import unittest
from . import multistep as ms
from .multi_collect import identity


class PlanTests(unittest.TestCase):
    def test_temporal_scope(self):
        p = [.8, .2]
        for mode, delta in (("turn", 0), ("fight", 1)):
            self.assertEqual(ms.continuation(mode, [1], {}, p, delta, 0), (1, True))
            self.assertEqual(ms.continuation(mode, [1], {}, p, 1-delta, 0), (0, False))
            self.assertEqual(ms.continuation(mode, [1], {}, p, delta, 1), (0, True))
        for phase in ("combat", "rewards", "shop", "map"):
            a, targeted = ms.continuation("map", [1, 0], dict(phase=phase), p, 0, 0)
            self.assertEqual((a, targeted), (1, True) if phase == "map" else (0, False))

    def test_scores(self):
        def result(w, hp, pots=1):
            return dict(scores=[[w, hp, pots]] * 4)
        for mode in ("fight", "turn"):
            self.assertTrue(ms.improves(mode, result(1, 8), result(1, 6)))
            self.assertFalse(ms.improves(mode, result(1, 8), result(1, 7)))
            self.assertFalse(ms.improves(mode, result(1, 8, 0), result(1, 6)))
        self.assertFalse(ms.improves("map", result(1, 40), result(1, 10)))
        self.assertTrue(ms.improves("map", result(1, 40), result(0, 0)))

    def test_all_first_actions_and_controls(self):
        for mode in ms.QUOTA:
            plans = ms.plans(mode, [.01, .98, .01])
            self.assertEqual(plans[0], (1, None))
            for i in range(3):
                self.assertIn((i, None), plans)
                self.assertTrue(any(a == i and s for a, s in plans))

    def test_disjoint_seeds(self):
        self.assertEqual(len({identity(i)[1] for i in range(900)}), 900)
        self.assertEqual([identity(i)[0] for i in range(10)], ["test", "dev"] + ["train"]*8)

    def test_replication(self):
        from .multi_recheck import robust, EXTRA

        ctrl = dict(scores=[[0, 0, 0]] * EXTRA, changed=0)
        def replication(n):
            win = dict(scores=[[1, 10, 0]] * n + [[0, 0, 0]] * (EXTRA-n), changed=n)
            return [ctrl, ctrl, win]
        self.assertFalse(robust("map", replication(1)))
        self.assertTrue(robust("map", replication(2)))
        arms = replication(6)
        arms[1] = arms[2]
        self.assertFalse(robust("turn", arms))

    def test_route_requires_a_later_fork(self):
        from .multi_publish import route_pair
        choices = [dict(type=k) for k in ("choose_node", "choose_node", "use_potion")]
        root = dict(total_floor=12, actions=choices)
        move = dict(action=1, greedy=0, state=dict(root))
        row = dict(state=root, first=0, paths=[[move]])
        self.assertFalse(route_pair(row))
        move["state"]["total_floor"] += 1
        self.assertTrue(route_pair(row))
        move["action"] = 2
        self.assertFalse(route_pair(row))
        move["action"] = 1
        row["first"] = 2
        self.assertFalse(route_pair(row))
