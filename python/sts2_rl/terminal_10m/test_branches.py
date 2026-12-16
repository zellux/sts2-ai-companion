import random
import unittest
from unittest.mock import Mock

from .branches import BranchEnv, CaptureEnv, Entry, digest, select_entries
from .env import TrainingSeeds
from .test_env import run_state


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.split = TrainingSeeds()
        self.seed = self.split.at(12)
        self.engine = Mock()
        self.start = run_state("map", [{}, {}])
        self.state = dict(self.start, hp=55)
        self.engine.run_reset.return_value = self.start
        self.engine.run_step.side_effect = [self.state, self.start]
        self.entries = {self.seed: Entry(12, [1], digest(self.state), 1)}

    def test_replay_counts_prefix_against_original_limit(self):
        env = BranchEnv(self.engine, 2, self.entries, self.split)
        self.assertEqual(env.reset(self.seed).state, self.state)
        self.engine.run_step.assert_called_once_with(1)
        self.assertEqual(env.step(0).truncation, "step_limit")

    def test_reject_wrong_state_and_seed(self):
        env = BranchEnv(self.engine, 3, self.entries, self.split)
        self.entries["heldout"] = self.entries[self.seed]
        with self.assertRaises(ValueError):
            env.reset("heldout")
        self.engine.run_reset.assert_not_called()
        self.state["hp"] = 7
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            env.reset(self.seed)

    def test_capture_and_review(self):
        candidates = {}
        env = CaptureEnv(self.engine, 2, candidates, random.Random(1))
        env.reset(self.seed)
        env.step(1)
        env.step(0)
        self.assertEqual(candidates[self.seed], (1, self.state))
        rng = random.Random(2)
        fresh = [Entry(i, [0], "hash", 2) for i in range(4)]
        old = list(self.entries.values())
        self.assertCountEqual(select_entries(fresh, [], 4, rng), fresh)
        self.assertEqual(select_entries(fresh, old, 2, rng)[1], old[0])

    def test_each_draw_learns_only_from_its_new_suffix(self):
        import torch
        from .learning import TrainingBatch, policy_episodes
        from .model import RunTransformer
        from .observation import RunEncoder
        from .test_env import combat_state

        encoder = RunEncoder()
        model = RunTransformer(encoder, width=32, layers=2, heads=4)
        state = combat_state()
        self.entries[self.seed] = Entry(12, [1], digest(state), 1)
        self.engine.run_step.side_effect = [state, run_state("victory"), state, run_state("game_over")]
        env = BranchEnv(self.engine, 2, self.entries, self.split)
        forks = policy_episodes([env], encoder, [self.seed] * 2, model, torch.device("cpu"))
        batch = TrainingBatch.build(forks, ppo=True)
        self.assertEqual(self.engine.run_step.call_count, 4)
        self.assertEqual(batch.actions, [0, 0])
        self.assertEqual(batch.returns, [1.0, 0.0])
        self.assertEqual(len(batch.old_log_probs), 2)
