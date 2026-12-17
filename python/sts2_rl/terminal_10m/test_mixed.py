from collections import Counter
import unittest
from unittest.mock import Mock

from .curriculum import (ARRIVE_ACT2, ARRIVE_ACT3, BOSS_ACT1, BOSS_ACT2, CurriculumEnv,
                         MIX_GOALS, Progress, mixed_assignment)
from .test_curriculum import event, state
from .train_curriculum import build_config


class MixedTests(unittest.TestCase):
    def test_reproducible_balanced_and_adaptive(self):
        goals = mixed_assignment([], 512, 42)
        self.assertEqual(Counter(goals), {g: 128 for g in MIX_GOALS})
        self.assertEqual(goals, mixed_assignment([], 512, 42))
        def batch(n):
            return dict(size=512, boss_arrivals=[512, 200, 0], boss_passes=[n, 100, 0])
        recent = [batch(250)] * 5
        stable = mixed_assignment(recent * 2, 512, 42)
        decline = mixed_assignment([batch(450)] * 5 + recent, 512, 42)
        self.assertGreater(decline.count(BOSS_ACT1), stable.count(BOSS_ACT1))
        self.assertEqual(set(decline), set(MIX_GOALS))
        self.assertEqual(len(decline), 512)

    def test_first_hit_per_assigned_goal(self):
        for goal, expected in zip(MIX_GOALS, (2, 3, 4, 5), strict=True):
            p = Progress()
            for i in range(3):
                floor = 17 + i * 15
                p.observe(state("map", floor - 1), event("combat", floor, "Boss", i), i*2+1, goal)
                p.observe(state("combat", floor, "Boss", i), event("rewards", floor), i*2+2, goal)
            self.assertEqual(p.hit, expected)
            self.assertEqual(p.passes, [1, 2, 3])

    def test_worker_reassigns_on_reset(self):
        engine = Mock()
        engine.run_reset.return_value = dict(state("map", 1), actions=[{}])
        env = CurriculumEnv(engine, 200, {"a": ARRIVE_ACT3, "b": BOSS_ACT2}, {})
        env.reset("a")
        self.assertEqual(env.target, ARRIVE_ACT3)
        env.reset("b")
        self.assertEqual(env.target, BOSS_ACT2)

    def test_invalid_modes(self):
        for opts in [dict(size=3), dict(initial_target=BOSS_ACT1), dict(boss_gate=True)]:
            with self.assertRaises(ValueError):
                build_config(mixed=True, **opts)
