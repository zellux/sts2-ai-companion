from collections import Counter
import unittest

from .curriculum import Progress, next_target, training_prefix
from .env import Transition
from .learning import Episode, Choice, TrainingBatch, episode_returns


def state(phase, floor, room="Monster", act=0):
    return dict(phase=phase, total_floor=floor, act_index=act, combat=dict(room=room))


def event(phase, floor, *args):
    return Transition(state(phase, floor, *args), float(phase == "victory"),
                      phase in ("victory", "game_over"), None)


def run(end):
    return Episode("S6TR1", end, [{}] * 5, [Choice(0)] * 5, [0.] * 4 + [end.reward],
                   Counter(), 0, None if end.terminated else 0.3)


class CurriculumTests(unittest.TestCase):
    def test_first_fight_and_natural_loss(self):
        p = Progress()
        p.observe(state("map", 1), event("combat", 2), 1, 0)
        self.assertIsNone(p.hit)
        p.observe(state("combat", 2), event("rewards", 2), 2, 0)
        p.observe(state("combat", 3), event("rewards", 3), 4, 0)
        self.assertEqual((p.first_win, p.hit, p.cleared), (2, 2, 3))
        for end in [event("game_over", 4), event("victory", 48),
                    Transition(state("map", 3), 0., False, "step_limit")]:
            original = run(end)
            prefix = training_prefix(original, p)
            self.assertEqual(prefix.rewards, [0., 1.])
            self.assertEqual(TrainingBatch.build([prefix], ppo=True).returns, [1., 1.])
            self.assertEqual(len(original.choices), 5)
            self.assertIsNone(prefix.bootstrap)

    def test_death_on_arrival_fails(self):
        p = Progress(first_win=1)
        p.observe(state("map", 3), event("combat", 4), 2, 4)
        p.observe(state("combat", 4), event("game_over", 4), 5, 4)
        self.assertEqual((p.reached, p.cleared, p.hit), (4, 3, None))
        self.assertEqual(episode_returns(training_prefix(run(event("game_over", 4)), p)).sum(), 0.)

    def test_floor_progress_without_more_fights(self):
        p = Progress(first_win=1)
        p.observe(state("map", 3), event("shop", 4), 2, 4)
        self.assertIsNone(p.hit)
        p.observe(state("shop", 4), event("map", 4), 3, 4)
        self.assertEqual(p.hit, 3)

    def test_boss_is_observed_without_bonus(self):
        p = Progress(first_win=1)
        p.observe(state("map", 16), event("combat", 17, "Boss"), 2, 20)
        p.observe(state("combat", 17, "Boss"), event("rewards", 17), 3, 20)
        self.assertEqual((p.arrivals, p.passes, p.hit), ([1], [1], None))
        p.observe(state("map", 50), event("combat", 51, "Boss", 2), 4, 51)
        self.assertEqual((p.arrivals, p.passes, p.hit), ([1, 3], [1], None))
        p.observe(state("combat", 51, "Boss", 2), event("game_over", 51), 5, 51)
        self.assertIsNone(p.hit)
        self.assertEqual(p.passes, [1])
        q = Progress(first_win=1)
        q.observe(state("combat", 48, "Boss", 2), event("victory", 48), 5, 51)
        self.assertEqual((q.hit, q.passes), (5, [3]))

    def test_median_and_saturation(self):
        def choose(values):
            return next_target([Progress(cleared=v, first_win=2 if v>=2 else None) for v in values])
        self.assertEqual(choose([1, 1, 2, 3]), 0)
        self.assertEqual(choose([1, 3, 4, 5]), 3)
        self.assertEqual(choose([1] + [4] * 9), 5)
        self.assertEqual(choose([4] * 256), 5)

    def test_ceiling_is_learned_from_real_victory(self):
        from .curriculum import VICTORY
        won = Progress(first_win=1, cleared=48, victory_floor=48)
        self.assertEqual(next_target([won] * 256), VICTORY)
        self.assertEqual(next_target([Progress(first_win=1, cleared=47)] * 256, 48), VICTORY)
        p = Progress(first_win=1)
        p.observe(state("map", 47), event("combat", 48, "Boss", 2), 2, VICTORY)
        self.assertIsNone(p.hit)
        p.observe(state("combat", 48, "Boss", 2), event("victory", 48), 3, VICTORY)
        self.assertEqual((p.hit, p.victory_floor), (3, 48))
