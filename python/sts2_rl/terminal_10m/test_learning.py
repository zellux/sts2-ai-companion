from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from . import checkpoint
from .env import FullRunEnv, Transition
from .evaluate_boss import BossEntry, RestoreBossEnv
from .learning import Choice, Episode, TrainingBatch, episode_returns, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder, collate
from .test_env import combat_state, run_state


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device = torch.device(os.environ.get("STS2_TERMINAL_TEST_DEVICE", "cpu"))
        cls.encoder = RunEncoder()

    def setUp(self):
        torch.manual_seed(7)
        self.model = RunTransformer(self.encoder, width=32, layers=2, heads=4).to(self.device)
        self.combat = self.encoder.encode(combat_state())
        self.macro = self.encoder.encode(run_state("rest_site", [
            {"type": "rest_option", "kind": "HEAL"}, {"type": "rest_option", "kind": "SMITH"},
        ]))

    def test_mask_padding_and_mixed_forward(self):
        with torch.no_grad():
            policy, value = self.model(collate([self.combat, self.macro], self.device))
            alone, alone_value = self.model(collate([self.combat], self.device))
            self.assertEqual(policy.probs[0, 1].item(), 0)
            self.assertEqual(policy.probs[0, 0].item(), 1)
            self.assertTrue(torch.isfinite(policy.entropy()).all())
            self.assertTrue((policy.sample((256,))[:, 0] == 0).all())
            torch.testing.assert_close(policy.probs[0, :1], alone.probs[0])
            torch.testing.assert_close(value[0], alone_value[0])

    def make_episode(self, phase: str, *, bootstrap: float | None = None) -> Episode:
        obs = [self.macro, self.combat, self.macro]
        with torch.no_grad():
            policy, value = self.model(collate(obs, self.device))
            actions = torch.tensor([0, 0, 1], device=self.device)
            choices = [Choice(*row) for row in zip(actions.tolist(), policy.log_prob(actions).tolist(), value.tolist())]
        terminated = phase in ("victory", "game_over")
        truncation = None if terminated else ("step_limit" if bootstrap is not None else "stopped")
        reward = float(phase == "victory")
        end = Transition(run_state(phase), reward, terminated, truncation)
        return Episode("S6TR0", end, obs, choices, [0.0, 0.0, reward],
                       Counter({"rest_site": 2, "combat": 1}), 1, bootstrap)

    def test_returns_span_combat_and_bootstrap_only_live_truncations(self):
        victory = self.make_episode("victory")
        loss = self.make_episode("game_over")
        cap = self.make_episode("map", bootstrap=0.375)
        stopped = self.make_episode("stopped")
        np.testing.assert_array_equal(episode_returns(victory), [1, 1, 1])
        np.testing.assert_array_equal(episode_returns(loss), [0, 0, 0])
        np.testing.assert_array_equal(episode_returns(cap), [0.375] * 3)
        self.assertIsNone(episode_returns(stopped))
        ppo = TrainingBatch.build([victory, loss, cap, stopped], ppo=True)
        self.assertEqual(ppo.returns, [1] * 3 + [0] * 3 + [0.375] * 3)
        bc = TrainingBatch.build([victory, stopped], ppo=False)
        self.assertEqual(bc.value_known, [True] * 3 + [False] * 3)

    def test_batched_runs_keep_seed_order_rewards_and_truncation_values(self):
        slow, fast = Mock(), Mock()
        slow.run_reset.return_value = combat_state()
        slow.run_step.side_effect = [combat_state(), combat_state()]
        fast.run_reset.side_effect = [combat_state(), combat_state()]
        fast.run_step.side_effect = [run_state("victory"), run_state("game_over")]
        envs = [FullRunEnv(slow, max_steps=2), FullRunEnv(fast, max_steps=2)]
        seeds = ["S6TR0", "S6TR1", "S6TR2"]
        episodes = policy_episodes(envs, self.encoder, seeds, self.model, self.device, greedy=True)
        self.assertEqual([episode.seed for episode in episodes], seeds)
        self.assertEqual([episode.rewards for episode in episodes], [[0, 0], [1], [0]])
        self.assertEqual([episode.end.truncation for episode in episodes], ["step_limit", None, None])
        with torch.no_grad():
            _, final_value = self.model(collate([self.combat], self.device))
        self.assertAlmostEqual(episodes[0].bootstrap, final_value.item(), places=6)
        for episode in episodes:
            self.assertTrue(all(choice.action == 0 for choice in episode.choices))

    def test_boss_ppo_excludes_prefix_and_resamples_repeated_entries(self):
        engine = Mock()
        boss = dict(combat_state(), act_index=2)
        boss["combat"]["room"] = "Boss"
        engine.run_reset.return_value = run_state("map", [{"type": "proceed"}])
        engine.run_step.side_effect = [boss, run_state("victory"), boss, run_state("game_over")]
        seed = "S6TR0"
        env = RestoreBossEnv(engine, 2, {seed: BossEntry((0,), boss)})
        episodes = policy_episodes([env], self.encoder, [seed, seed], self.model, self.device)
        batch = TrainingBatch.build(episodes, ppo=True)
        self.assertEqual(env.verified_entries, 2)
        self.assertEqual(engine.run_step.call_count, 4)
        self.assertEqual(batch.actions, [0, 0])
        self.assertEqual(batch.returns, [1.0, 0.0])
        self.assertEqual(len(batch.old_log_probs), 2)

    def test_kl_stops_across_epochs_and_measures_frozen_policy(self):
        frozen = deepcopy(self.model).eval().requires_grad_(False)
        data = TrainingBatch.build([self.make_episode("victory"), self.make_episode("game_over")], ppo=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        with self.assertRaises(ValueError):
            update(self.model, opt, data, self.device, batch_size=6, epochs=4, ppo=True, target_kl=0)
        stats = update(self.model, opt, data, self.device, batch_size=6, epochs=4, ppo=True,
                       target_kl=1e-8, kl_interval=1, reference=frozen, entropy_coef=0)
        self.assertTrue(stats["early_stop"])
        self.assertEqual(stats["optimizer_steps"], 1)
        self.assertEqual(stats["optimized_transitions"], 6)
        self.assertEqual(stats["planned_steps"], 4)
        self.assertGreater(stats["policy_kl"], 1e-8)
        self.assertAlmostEqual(stats["reference_kl"], stats["policy_kl"], places=5)
        self.assertEqual(stats["clip_fraction"], 0)
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))

    def test_kl_without_crossing_preserves_update_and_rng(self):
        data = TrainingBatch.build([self.make_episode("game_over")], ppo=True)
        original = deepcopy(self.model)
        rng = torch.get_rng_state()
        for model, limit in [(original, None), (self.model, 100.0)]:
            torch.set_rng_state(rng)
            stats = update(model, torch.optim.AdamW(model.parameters()), data, self.device,
                           batch_size=2, epochs=1, ppo=True, target_kl=limit)
        self.assertFalse(stats["early_stop"])
        self.assertEqual(stats["optimizer_steps"], 2)
        self.assertNotIn("explained_variance", stats)
        for x, y in zip(original.parameters(), self.model.parameters(), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_zero_entropy_removes_exploration_gradient_only(self):
        # Zero both advantage and value error so only the bonus can move the policy.
        with torch.no_grad():
            policy, value = self.model(collate([self.macro], self.device))
            data = TrainingBatch(observations=[self.macro], actions=[0],
                                 returns=value.tolist(), old_values=value.tolist(),
                                 old_log_probs=policy.logits[:, 0].tolist(), value_known=[True])
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        off = update(self.model, optimizer, data, self.device,
                     batch_size=1, epochs=1, ppo=True, entropy_coef=0.0)
        self.assertGreater(off["entropy"], 0)
        self.assertEqual(off["grad_norm"], 0)
        on = update(self.model, optimizer, data, self.device, batch_size=1, epochs=1, ppo=True)
        self.assertGreater(on["grad_norm"], 0)

    def test_bc_victory_weight_applies_to_actor_loss_only(self):
        data = TrainingBatch(
            observations=[self.macro, self.macro],
            actions=[0, 1], returns=[1.0, 0.0], value_known=[True, True],
        )
        with torch.no_grad():
            policy, value = self.model(collate(data.observations, self.device))
            log_prob = policy.log_prob(torch.tensor(data.actions, device=self.device))
            expected_actor = -(4 * log_prob[0] + log_prob[1]) / 5
            expected_value = ((value[0] - 1) ** 2 + value[1] ** 2) / 2
        optimizer = torch.optim.AdamW(self.model.parameters())
        stats = update(self.model, optimizer, data, self.device,
                       batch_size=2, epochs=1, ppo=False, bc_victory_weight=4)
        self.assertAlmostEqual(stats["actor_loss"], expected_actor.item(), places=6)
        self.assertAlmostEqual(stats["value_loss"], expected_value.item(), places=6)

    def test_bc_and_ppo_update_both_heads_and_shared_transformer_then_resume(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        for ppo in (False, True):
            episodes = [self.make_episode("victory"), self.make_episode("game_over")]
            data = TrainingBatch.build(episodes, ppo=ppo)
            stats = update(self.model, optimizer, data, self.device, batch_size=6, epochs=1, ppo=ppo)
            self.assertGreater(stats["grad_norm"], 0)
            for name in ("policy", "value", "transformer"):
                self.assertGreater(stats[f"{name}_weight_change_max"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            settings = {"max_steps": 2500}
            checkpoint.save(path, self.model, optimizer, self.device, next_seed=10004,
                            updates=1, settings=settings)
            torch.rand(4, device="cpu")
            expected_draw = torch.rand(4, device=self.device)

            resumed = RunTransformer(self.encoder, width=32, layers=2, heads=4).to(self.device)
            resumed_optimizer = torch.optim.AdamW(resumed.parameters())
            cursor = checkpoint.load(path, resumed, resumed_optimizer, self.device)
            self.assertEqual(cursor, (10004, 1, settings))
            torch.rand(4, device="cpu")
            torch.testing.assert_close(torch.rand(4, device=self.device), expected_draw, rtol=0, atol=0)

            data = TrainingBatch.build([self.make_episode("victory")], ppo=True)
            rng = torch.get_rng_state()
            update(self.model, optimizer, data, self.device, batch_size=2, epochs=1, ppo=True)
            torch.set_rng_state(rng)
            update(resumed, resumed_optimizer, data, self.device, batch_size=2, epochs=1, ppo=True)
            for actual, expected in zip(resumed.parameters(), self.model.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
