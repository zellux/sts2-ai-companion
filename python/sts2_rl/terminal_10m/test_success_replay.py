import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from .branches import Entry, digest
from .env import FullRunEnv, TrainingSeeds
from .success_replay import WinPath, archive_wins, select, summarize_groups
from .test_env import run_state


def episode(seed, phase):
    end = SimpleNamespace(state=run_state(phase), terminated=phase in ("victory", "game_over"))
    return SimpleNamespace(seed=seed, choices=[SimpleNamespace(action=0)] * 3, end=end)


class SuccessReplayTests(unittest.TestCase):
    def test_full_training_win_only_and_no_forced_decisions(self):
        split = TrainingSeeds()
        engine = Mock()
        forced = run_state("map", [{}])
        eligible = run_state("map", [{}, {}])
        engine.run_reset.return_value = forced
        engine.run_step.side_effect = [forced, eligible, run_state("victory")]
        env = FullRunEnv(engine, 3)
        runs = [episode(split.at(i), phase) for i, phase in enumerate(("game_over", "victory", "stopped"))]
        paths = archive_wins(runs, 0, 1, env, split)
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].actions, [0] * 3)
        self.assertEqual(paths[0].sample(random.Random(0)), Entry(1, [0, 0], digest(eligible), 1))
        engine.run_reset.assert_called_once_with(split.at(1), character="Ironclad", ascension=0, act1="Overgrowth")
        with self.assertRaises(ValueError):
            archive_wins([episode("S6DEV0", "victory")], 0, 1, env, split)
        engine.run_step.side_effect = [forced, eligible, run_state("game_over")]
        with self.assertRaisesRegex(RuntimeError, "verification"):
            archive_wins(runs, 0, 1, env, split)

    def test_pool_shortage_and_unique_seeds(self):
        fresh = [Entry(i, [1], "fp", 2) for i in range(100, 356)]
        for n in (0, 1, 16, 20):
            pool = [WinPath(i, 1, [0, 1], ["fp", None]) for i in range(n)]
            entries, labels = select(fresh, pool, 32, random.Random(0))
            self.assertEqual(len({e.offset for e in entries}), 32)
            self.assertEqual(labels.count("success"), min(n, 16))
            self.assertEqual(labels.count("fallback"), max(0, 16 - n))
            self.assertEqual(labels.count("ordinary"), 16)
        pool = [WinPath(entries[0].offset, 2, [0, 1], ["fp", None])]
        _, labels = select(fresh, pool, 32, random.Random(0))
        self.assertNotIn("success", labels)

    def test_fresh_results_only_and_step_accounting(self):
        w, l, t = [episode("seed", p) for p in ("victory", "game_over", "stopped")]
        groups = [[l] * 4, [w, l, l, l], [w] * 4, [l, l, t, l]]
        stats = summarize_groups([Entry(1, [0, 1], "fp", 1)] * 4,
                                 ["success", "ordinary", "fallback", "success"], groups)
        self.assertEqual(stats["success"]["wins"], 0)
        self.assertEqual(stats["success"]["all_loss"], 1)
        self.assertEqual(stats["success"]["incomplete"], 1)
        self.assertEqual(stats["ordinary"]["mixed"], 1)
        self.assertEqual(stats["fallback"]["all_win"], 1)
        self.assertEqual(stats["success"]["replay_steps"], 16)
        self.assertEqual(stats["success"]["suffix_steps"], 24)
