import unittest
from unittest.mock import Mock

from combat import Combat

from .evaluate_boss import BossEntry, RestoreBossEnv, summarize
from .test_env import combat_state, run_state


class BossEvaluationTests(unittest.TestCase):
    def test_prefix_counts_towards_limit_and_entry_must_match(self):
        engine = Mock(spec=Combat)
        engine.run_reset.return_value = run_state("map", [{"type": "proceed"}])
        boss = dict(combat_state(), act_index=2)
        boss["combat"]["room"] = "Boss"
        engine.run_step.side_effect = [boss, boss, dict(boss, gold=0)]
        env = RestoreBossEnv(engine, 2, {"S6TR0": BossEntry((0,), boss)})
        self.assertEqual(env.reset("S6TR0").state, boss)
        self.assertEqual(env.step(0).truncation, "step_limit")
        with self.assertRaisesRegex(RuntimeError, "snapshot"):
            env.reset("S6TR0")
        self.assertEqual(env.verified_entries, 1)

    def test_attempt_rate_and_entry_coverage(self):
        def trial(win):
            return {"victory": win, "truncation": None}

        stats = summarize([
            {"greedy": trial(g), "sampled": [trial(a), trial(b)]}
            for g, a, b in [(True, False, False), (False, True, False), (False, False, True)]
        ])
        self.assertEqual(stats["sampled_win_rate"], 2 / 6)
        self.assertEqual(stats["sample_minus_greedy_rate"], 0)
        self.assertEqual(stats["sample_wins_on_greedy_losses"], 2)
        self.assertEqual(stats["greedy_wins_with_all_samples_losing"], 1)
