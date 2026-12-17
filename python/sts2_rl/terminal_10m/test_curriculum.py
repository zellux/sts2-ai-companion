from collections import Counter
import unittest

from .curriculum import (
    BOSS_ACT1,
    BOSS_ACT2,
    FIRST_FIGHT,
    VICTORY,
    Progress,
    next_target,
    next_target_boss_gate,
    parse_target,
    training_prefix,
)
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

    def test_boss_kill_goal_requires_actual_defeat(self):
        p = Progress(first_win=1, cleared=15)
        p.observe(state("map", 16), event("combat", 17, "Boss", 0), 2, BOSS_ACT1)
        self.assertEqual((p.arrivals, p.cleared, p.hit), ([1], 16, None))
        p.observe(state("combat", 17, "Boss", 0), event("game_over", 17, "Boss", 0), 3, BOSS_ACT1)
        self.assertIsNone(p.hit)
        self.assertEqual(p.passes, [])

        w = Progress(first_win=1, cleared=15)
        w.observe(state("map", 16), event("combat", 17, "Boss", 0), 2, BOSS_ACT1)
        self.assertIsNone(w.hit)
        w.observe(state("combat", 17, "Boss", 0), event("rewards", 17), 3, BOSS_ACT1)
        self.assertEqual((w.passes, w.hit), ([1], 3))
        # Later loss in Act 2 never cancels the recorded Boss kill hit.
        w.observe(state("combat", 21, "Monster", 1), event("game_over", 21, "Monster", 1), 5, BOSS_ACT1)
        self.assertEqual(w.hit, 3)

        b2 = Progress(first_win=1, cleared=31, arrivals=[1], passes=[1])
        b2.observe(state("map", 32, act=1), event("combat", 33, "Boss", 1), 2, BOSS_ACT2)
        self.assertIsNone(b2.hit)
        b2.observe(state("combat", 33, "Boss", 1), event("rewards", 33, "Monster", 1), 4, BOSS_ACT2)
        self.assertEqual((b2.passes, b2.hit), ([1, 2], 4))

    def test_boss_gate_promotion_hysteresis_and_graduation(self):
        def make(cleared, arrivals=(), passes=(), hit=1):
            return Progress(
                first_win=1 if cleared >= 1 else None,
                cleared=cleared,
                arrivals=list(arrivals),
                passes=list(passes),
                hit=hit,
            )

        # Arm F Round 95 shape: 82% arrive at A1 Boss, 30% beat it, median is 16 -> promote to BOSS_ACT1.
        r95 = ([make(12, hit=None)] * 18 + [make(16, [1], [], hit=1)] * 52 +
               [make(22, [1], [1], hit=1)] * 30)
        self.assertEqual(next_target_boss_gate(r95, 16), BOSS_ACT1)

        # Stay on BOSS_ACT1 while kill rate is 30% (do NOT fall back to median 16).
        boss_mid = ([make(12, hit=None)] * 18 + [make(16, [1], [], hit=None)] * 52 +
                    [make(22, [1], [1], hit=1)] * 30)
        self.assertEqual(next_target_boss_gate(boss_mid, BOSS_ACT1), BOSS_ACT1)

        # Stay on BOSS_ACT1 even if kill rate is 5% as long as arrival >= 50%.
        boss_early = ([make(12, hit=None)] * 40 + [make(16, [1], [], hit=None)] * 55 +
                      [make(22, [1], [1], hit=1)] * 5)
        self.assertEqual(next_target_boss_gate(boss_early, BOSS_ACT1), BOSS_ACT1)

        # Demote from BOSS_ACT1 only when both kill < 10% and arrival < 50%.
        boss_collapsed = ([make(8, hit=None)] * 40 + [make(10, hit=None)] * 20 +
                          [make(16, [1], [], hit=None)] * 35 + [make(21, [1], [1], hit=1)] * 5)
        self.assertEqual(next_target_boss_gate(boss_collapsed, BOSS_ACT1), 10)

        # Graduate BOSS_ACT1 once >= 50% beat Act 1 Boss -> move to Act 2 median floor.
        grad_a1 = ([make(16, [1], [], hit=None)] * 48 + [make(22, [1], [1], hit=1)] * 52)
        self.assertEqual(next_target_boss_gate(grad_a1, BOSS_ACT1), 22)

        # Anti-regression in Act 2: A1 pass dips to 45%, hit_rate on floor 22 is 35% (>=10%) -> stay at 22.
        a2_dip = ([make(16, [1], [], hit=None)] * 55 + [make(20, [1], [1], hit=None)] * 10 +
                  [make(24, [1], [1], hit=1)] * 35)
        self.assertEqual(next_target_boss_gate(a2_dip, 22), 22)

        # Act 2 Boss gate triggers at >= 70% arrival or >= 20% pass, then graduates to Act 3 / VICTORY.
        a2_gate = ([make(25, [1], [1], hit=None)] * 25 + [make(32, [1, 2], [1], hit=1)] * 55 +
                   [make(38, [1, 2], [1, 2], hit=1)] * 20)
        self.assertEqual(next_target_boss_gate(a2_gate, 32), BOSS_ACT2)
        a3_gate = ([make(40, [1, 2], [1, 2], hit=None)] * 28 + [make(47, [1, 2, 3], [1, 2], hit=1)] * 72)
        self.assertEqual(next_target_boss_gate(a3_gate, 45), VICTORY)

        # Ordinary floor promotes at 75% and holds via hysteresis when 10% <= hit_rate < 75%.
        fl_hold = [make(6, hit=None)] * 60 + [make(8, hit=1)] * 40
        self.assertEqual(next_target_boss_gate(fl_hold, 8), 8)
        fl_up = [make(6, hit=None)] * 25 + [make(8, hit=1)] * 75
        self.assertEqual(next_target_boss_gate(fl_up, 8), 9)

    def test_parse_target_and_arm_f_config_compat(self):
        from .train_curriculum import CONFIG, build_config
        self.assertEqual(parse_target("first"), FIRST_FIGHT)
        self.assertEqual(parse_target("boss1"), BOSS_ACT1)
        self.assertEqual(parse_target("boss2"), BOSS_ACT2)
        self.assertEqual(parse_target("victory"), VICTORY)
        self.assertEqual(parse_target("16"), 16)
        with self.assertRaises(ValueError):
            parse_target("-5")
        self.assertEqual(build_config(), CONFIG)
        scaled = build_config(boss_gate=True, size=512, batch_size=128)
        self.assertEqual((scaled["arm"], scaled["size"], scaled["batch_size"]), ("F2", 512, 128))
        with self.assertRaises(ValueError):
            build_config(size=0)
        with self.assertRaises(ValueError):
            build_config(batch_size=0)
        f3 = build_config(boss_gate=True, size=512, batch_size=128, seed_prefix="S6TRB",
                          boss_arrive_promote=0.50, boss_pass_promote=0.15)
        self.assertEqual((f3["seed_prefix"], f3["boss_arrive_promote"], f3["boss_pass_promote"]),
                         ("S6TRB", 0.50, 0.15))
        with self.assertRaises(ValueError):
            build_config(boss_arrive_promote=0.50)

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
