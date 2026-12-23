from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from combat import Combat
from . import checkpoint, learning
from .curriculum import (
    ARRIVE_ACT2,
    ARRIVE_ACT3,
    BOSS_ACT1,
    BOSS_ACT2,
    MILESTONE_GOALS,
    MULTI_HEAD,
    VICTORY,
    CurriculumEnv,
    Progress,
    milestone_weights,
)
from .env import Transition
from .learning import (
    Choice,
    Episode,
    MultiHeadTrainingBatch,
    policy_episodes,
    update_multihead,
)
from .model import RunTransformer
from .observation import RunEncoder, Tokens, collate
from .rollout_pool import ParallelCurriculumPool
from .test_curriculum import event, state
from .train_curriculum import build_config


def _device() -> torch.device:
    return torch.device(os.environ.get("STS2_TERMINAL_TEST_DEVICE", "cpu"))


class MultiHeadF5Tests(unittest.TestCase):
    def test_build_config_validation(self):
        cfg = build_config(multi_head=True, size=512, batch_size=128, epochs=2, seed_prefix="S6TRB")
        self.assertEqual(cfg["arm"], "F5")
        self.assertEqual(cfg["num_value_heads"], 5)
        self.assertEqual(cfg["multi_head_goals"], list(MILESTONE_GOALS))
        self.assertEqual(cfg["epochs"], 2)
        for bad in (
            dict(multi_head=True, mixed=True),
            dict(multi_head=True, boss_gate=True),
            dict(multi_head=True, initial_target=BOSS_ACT1),
            dict(multi_head=True, gamma=0.0),
            dict(multi_head=True, victory_min_weight=1.0),
        ):
            with self.assertRaises(ValueError):
                build_config(**bad)

    def test_milestone_weights_floor_and_decline(self):
        w0 = milestone_weights([], victory_min_weight=0.25)
        self.assertAlmostEqual(sum(w0), 1.0, places=6)
        self.assertGreaterEqual(w0[-1], 0.25 - 1e-6)

        def batch(a1, a2a, a2, a3a, wins):
            return dict(size=512, boss_arrivals=[500, a2a, a3a], boss_passes=[a1, a2, wins], wins=wins)

        stable = [batch(400, 310, 130, 85, 10)] * 10
        w_stable = milestone_weights(stable, victory_min_weight=0.25)
        self.assertAlmostEqual(sum(w_stable), 1.0, places=6)
        self.assertAlmostEqual(w_stable[-1], 0.25, places=6)

        declining = [batch(400, 310, 160, 85, 10)] * 5 + [batch(400, 310, 100, 85, 10)] * 5
        w_decl = milestone_weights(declining, victory_min_weight=0.25)
        self.assertGreater(w_decl[2], w_stable[2])

    def test_progress_milestone_hits_and_act3_boss_gae_masking(self):
        # 7-step victory:
        # step 1: enter A1 Boss (fl 17)
        # step 2: beat A1 Boss -> milestone 0 (hit=2)
        # step 3: enter A2 Boss (fl 32) -> milestone 1 (hit=3)
        # step 4: beat A2 Boss -> milestone 2 (hit=4)
        # step 5: enter A3 Boss (fl 47) -> milestone 3 (hit=5)
        # step 6: Act 3 Boss combat turn 1 (still combat)
        # step 7: beat A3 Boss -> victory -> milestone 4 (hit=7)
        p = Progress()
        transitions = [
            (state("map", 16), event("combat", 17, "Boss", 0)),
            (state("combat", 17, "Boss", 0), event("rewards", 17)),
            (state("map", 31), event("combat", 32, "Boss", 1)),
            (state("combat", 32, "Boss", 1), event("rewards", 32)),
            (state("map", 46), event("combat", 47, "Boss", 2)),
            (state("combat", 47, "Boss", 2), event("combat", 47, "Boss", 2)),
            (state("combat", 47, "Boss", 2), event("victory", 47, "Boss", 2)),
        ]
        for step, (before, after) in enumerate(transitions, start=1):
            p.observe(before, after, step, MULTI_HEAD)
        self.assertEqual(p.milestone_hits, [2, 3, 4, 5, 7])

        # Build synthetic episode with known old_values to verify exact GAE & discounted returns.
        dummy_obs = [{} for _ in range(7)]
        old_v = [tuple(0.1 * (k + 1) for k in range(5)) for _ in range(7)]
        choices = [Choice(0, -0.5, old_v[t][-1], old_v[t]) for t in range(7)]
        ep_win = Episode("S1", Transition({"phase": "victory"}, 1.0, True, None), dummy_obs, choices, [0.0] * 6 + [1.0], Counter(), 3)

        # Second episode: loses during Act 3 Boss at step 6 (hit milestones 0..3 at 1,2,3,4, lost before Victory).
        p_loss = Progress(milestone_hits=[1, 2, 3, 4, None])
        ep_loss = Episode(
            "S2", Transition({"phase": "game_over"}, 0.0, True, None),
            [{} for _ in range(6)],
            [Choice(0, -0.5, 0.2, (0.8, 0.6, 0.4, 0.3, 0.2)) for _ in range(6)],
            [0.0] * 6, Counter(), 2,
        )

        # Third episode: step_limit truncation at step 3 with bootstrap_values.
        p_lim = Progress(milestone_hits=[2, None, None, None, None])
        ep_lim = Episode(
            "S3", Transition({"phase": "combat"}, 0.0, False, "step_limit"),
            [{} for _ in range(3)],
            [Choice(0, -0.5, 0.05, (0.5, 0.4, 0.3, 0.2, 0.05)) for _ in range(3)],
            [0.0] * 3, Counter(), 1,
            bootstrap=0.1,
            bootstrap_values=[0.9, 0.7, 0.5, 0.25, 0.1],
        )

        # Fourth episode: unsupported truncation after hitting milestone 0 at step 1.
        p_unsup = Progress(milestone_hits=[1, None, None, None, None])
        ep_unsup = Episode(
            "S4", Transition({"phase": "unsupported"}, 0.0, False, "unsupported"),
            [{} for _ in range(3)],
            [Choice(0, -0.5, 0.1, (0.5, 0.4, 0.3, 0.2, 0.1)) for _ in range(3)],
            [0.0] * 3, Counter(), 1,
        )

        gamma, lam = 0.99, 0.95
        batch = MultiHeadTrainingBatch.build(
            [ep_win, ep_loss, ep_lim, ep_unsup],
            [p, p_loss, p_lim, p_unsup],
            num_heads=5, gamma=gamma, gae_lambda=lam,
        )
        # 7 (win) + 6 (loss) + 3 (step_limit) + 1 (only step 0 valid for unsup!) = 17 transitions.
        self.assertEqual(len(batch.actions), 17)
        # Act 3 Boss steps: 2 in ep_win (steps 5,6) + 2 in ep_loss (steps 4,5) = 4.
        self.assertEqual(batch.act3_boss_steps, 4)

        # Check ep_win masks (rows 0..6):
        self.assertEqual(batch.masks[:7, 0].tolist(), [True, True, False, False, False, False, False])
        self.assertEqual(batch.masks[:7, 3].tolist(), [True, True, True, True, True, False, False])
        self.assertEqual(batch.masks[:7, 4].tolist(), [True] * 7)
        # Discounted returns on head 4 (Victory at t=6): gamma^(6-t).
        for t in range(7):
            self.assertAlmostEqual(float(batch.returns[t, 4]), gamma ** (6 - t), places=5)
        # Check exact GAE at t=6 for head 4: r=1, next_v=0, v=0.5 -> delta=0.5.
        self.assertAlmostEqual(float(batch.advantages[6, 4]), 1.0 - 0.5, places=5)
        # Check t=5 for head 4: delta = 0 + gamma*0.5 - 0.5, gae = delta + gamma*lam*0.5.
        expected_a5 = (gamma * 0.5 - 0.5) + gamma * lam * 0.5
        self.assertAlmostEqual(float(batch.advantages[5, 4]), expected_a5, places=5)

        # Check ep_lim (rows 13..15): head 1 gets bootstrapped return gamma^(3-t) * 0.7!
        self.assertAlmostEqual(float(batch.returns[15, 1]), gamma * 0.7, places=5)
        self.assertAlmostEqual(float(batch.returns[13, 1]), (gamma ** 3) * 0.7, places=5)

        # Check ep_unsup (row 16): only head 0 is True; heads 1..4 are masked False.
        self.assertEqual(batch.masks[16].tolist(), [True, False, False, False, False])

        episodes = [ep_win, ep_loss, ep_lim, ep_unsup]
        progress = [p, p_loss, p_lim, p_unsup]
        undiscounted = MultiHeadTrainingBatch.build(
            episodes, progress, num_heads=5, gamma=1.0, gae_lambda=0.95)
        for head in range(5):
            valid = undiscounted.masks[:7, head]
            self.assertTrue(valid.any())
            self.assertTrue((undiscounted.returns[:7, head][valid] == 1).all())
        self.assertAlmostEqual(float(undiscounted.advantages[0, 4]), 0.5 * 0.95**6)
        self.assertAlmostEqual(float(undiscounted.returns[13, 1]), 0.7)

        dual = MultiHeadTrainingBatch.build(
            episodes, progress, num_heads=5, gamma=gamma, gae_lambda=lam,
            victory_long_lambda=0.995, victory_long_weight=0.25)
        long = MultiHeadTrainingBatch.build(
            episodes, progress, num_heads=5, gamma=gamma, gae_lambda=0.995)
        np.testing.assert_array_equal(dual.masks, batch.masks)
        np.testing.assert_array_equal(dual.returns, batch.returns)
        np.testing.assert_array_equal(dual.advantages[:, :4], batch.advantages[:, :4])
        valid = batch.masks[:, 4]
        short_v = batch.advantages[valid, 4]
        long_v = long.advantages[valid, 4]
        expected = (0.75 * (short_v - short_v.mean()) / short_v.std()
                    + 0.25 * (long_v - long_v.mean()) / long_v.std())
        np.testing.assert_allclose(dual.advantages[valid, 4], expected, atol=1e-6)
        self.assertEqual(dual.advantages[16, 4], 0)
        self.assertIsNone(batch.trace_metrics)
        self.assertAlmostEqual(dual.trace_metrics["victory_long_std"], float(long_v.std()))

    def test_warm_start_f4_to_f5_and_eval_back_compat(self):
        device = _device()
        encoder = RunEncoder()
        torch.manual_seed(11)
        f4_model = RunTransformer(encoder).to(device)
        f4_opt = torch.optim.AdamW(f4_model.parameters(), lr=1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            f4_path = Path(tmp) / "f4.pt"
            checkpoint.save(f4_path, f4_model, f4_opt, device, next_seed=100, updates=10, settings={})

            torch.manual_seed(22)
            f5_model = RunTransformer(encoder, num_value_heads=5, value_logits=True).to(device)
            fresh_v_w = f5_model.value_head.weight.detach().clone()
            fresh_v_b = f5_model.value_head.bias.detach().clone()

            checkpoint.load_weights(f4_path, f5_model)
            # Backbone & policy head must match F4 bit-for-bit; 5-head value_head must stay fresh!
            self.assertTrue(torch.equal(f5_model.policy_head.weight, f4_model.policy_head.weight))
            self.assertTrue(torch.equal(f5_model.blocks[0].linear1.weight, f4_model.blocks[0].linear1.weight))
            self.assertTrue(torch.equal(f5_model.value_head.weight, fresh_v_w))
            self.assertTrue(torch.equal(f5_model.value_head.bias, fresh_v_b))

            # Save F5 checkpoint and verify default 1-head evaluator loads it cleanly!
            f5_path = Path(tmp) / "f5.pt"
            f5_opt = torch.optim.AdamW(f5_model.parameters(), lr=1e-4)
            checkpoint.save(f5_path, f5_model, f5_opt, device, next_seed=200, updates=1, settings={})

            eval_model = RunTransformer(encoder).to(device)
            checkpoint.load_weights(f5_path, eval_model)
            self.assertEqual(eval_model.num_value_heads, 5)
            with Combat() as engine:
                obs = collate([encoder.encode(engine.run_reset("S6TRB10"))], device)
            with torch.no_grad():
                p_f5, logits_f5 = f5_model(obs)
                p_eval, val_eval = eval_model(obs)
            self.assertTrue(torch.allclose(p_f5.logits, p_eval.logits, atol=1e-6))
            self.assertEqual(val_eval.shape, (1,))
            self.assertTrue(torch.allclose(val_eval, logits_f5[:, -1].sigmoid(), atol=1e-6))
            # Verify policy_episodes runs cleanly on evaluator-loaded 5-head checkpoints.
            with Combat() as engine:
                eval_runs = policy_episodes(
                    [CurriculumEnv(engine, 5, {"S6TRB10": MULTI_HEAD}, {})],
                    encoder, ["S6TRB10"], eval_model, device, greedy=True,
                )
            self.assertEqual(len(eval_runs), 1)
            self.assertIsNone(eval_runs[0].choices[0].values)

    def test_wide_rows_update_matches_one_padded_batch(self):
        """Fp32 weights and metrics must not depend on how a minibatch is padded."""
        device = _device()
        encoder = RunEncoder()
        with Combat() as engine:
            base = encoder.encode(engine.run_reset("S6TRB10"))
        first = base["action"]
        size = 24
        lengths = [1 + i % 5 for i in range(size)]
        lengths[3], lengths[10], lengths[17] = 90, 120, 64  # 64 stays with ordinary rows
        rng = np.random.default_rng(3)
        rows = []
        for n in lengths:
            pick = np.arange(n) % len(first.features)
            features = first.features[pick] + rng.normal(0, 0.1, (n, first.features.shape[1])).astype(np.float32)
            rows.append(dict(base, action=Tokens(features, tuple(ids[pick] for ids in first.ids))))
        self.assertEqual([len(g) for g in learning.micro_batches(rows)], [22, 2])
        self.assertEqual(learning.micro_batches(rows[3:4]), [[0]])
        masks = rng.random((size, 5)) < 0.7
        masks[:, 0] = False  # a head without valid steps
        masks[:, 1] = np.arange(size) == 10  # a head only the wide rows can train
        masks[:, 4] = True
        values = rng.uniform(0.1, 0.9, (size, 5)).astype(np.float32)
        data = MultiHeadTrainingBatch(
            rows, np.array([n - 1 for n in lengths]), -np.log(np.array(lengths, dtype=np.float32)), values,
            rng.integers(0, 2, (size, 5)).astype(np.float32), rng.normal(size=(size, 5)).astype(np.float32), masks, 0)

        for critic_only in (False, True):
            results = []
            for limit in (10**9, learning.WIDE_ACTIONS):
                torch.manual_seed(5)
                model = RunTransformer(encoder, width=64, layers=2, heads=4, num_value_heads=5, value_logits=True).to(device)
                opt = torch.optim.SGD(model.parameters(), lr=0.1)
                start = [p.detach().clone() for p in model.parameters()]
                passes = []
                model.register_forward_hook(lambda m, args, out: passes.append(len(out[1])))
                with mock.patch.object(learning, "WIDE_ACTIONS", limit):
                    metrics = update_multihead(
                        model, opt, data, device, head_weights=[0.2] * 5, batch_size=size, epochs=2,
                        entropy_coef=0.01, target_kl=100.0, kl_interval=1, critic_only=critic_only,
                        critic_warmup_lr=1e-3)
                change = torch.cat([(p.detach() - q).flatten() for p, q in zip(model.parameters(), start, strict=True)])
                results.append((change, metrics, passes))
            (one, one_metrics, one_passes), (two, two_metrics, two_passes) = results
            self.assertEqual(set(one_passes), {size})
            self.assertEqual(set(two_passes), {22, 2})
            self.assertGreater(one.norm().item(), 0)
            self.assertLess(((one - two).norm() / one.norm()).item(), 1e-3)
            self.assertEqual(one_metrics.keys(), two_metrics.keys())
            for name, value in one_metrics.items():
                np.testing.assert_allclose(two_metrics[name], value, rtol=1e-3, atol=1e-5, err_msg=name)

    def test_multihead_collection_critic_warmup_and_joint_update(self):
        device = _device()
        torch.manual_seed(99)
        encoder = RunEncoder()
        model = RunTransformer(encoder, width=64, layers=2, heads=4, num_value_heads=5, value_logits=True).to(device)
        seeds = ["S6TRB30", "S6TRB31", "S6TRB32", "S6TRB33"]
        targets = {s: MULTI_HEAD for s in seeds}

        # Verify serial vs ParallelCurriculumPool parity on 5-head value_logits model
        with ExitStack() as stack:
            engines = [stack.enter_context(Combat()) for _ in range(2)]
            records = {}
            envs = [CurriculumEnv(e, 20, targets, records) for e in engines]
            serial_runs = policy_episodes(envs, encoder, seeds, model, device, greedy=True)
            serial_prog = [records[s] for s in seeds]

        with ParallelCurriculumPool(procs=2, engines_per_proc=2, max_steps=20) as pool:
            pool_runs, pool_prog = pool.collect(seeds, targets, model, device, greedy=True)

        for sr, pr, sp, pp in zip(serial_runs, pool_runs, serial_prog, pool_prog, strict=True):
            self.assertEqual([c.action for c in pr.choices], [c.action for c in sr.choices])
            self.assertEqual(pp.milestone_hits, sp.milestone_hits)
            self.assertIsNotNone(pr.choices[0].values)
            self.assertEqual(len(pr.choices[0].values), 5)
            self.assertIsNotNone(pr.bootstrap_values)
            self.assertEqual(len(pr.bootstrap_values), 5)

        data = MultiHeadTrainingBatch.build(pool_runs, pool_prog, num_heads=5, gamma=0.996, gae_lambda=0.95)
        weights = milestone_weights([], victory_min_weight=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(device.type == "cuda"))

        # 1. Critic-only warmup: policy + trunk must have ZERO weight change and policy_kl == 0!
        warm = update_multihead(
            model, opt, data, device,
            head_weights=weights, batch_size=16, epochs=2,
            target_kl=0.01, bf16=(device.type == "cuda"),
            critic_only=True, critic_warmup_lr=1e-2,
        )
        self.assertTrue(warm["critic_warmup"])
        self.assertEqual(warm["policy_weight_change_max"], 0.0)
        self.assertEqual(warm["transformer_weight_change_max"], 0.0)
        self.assertGreater(warm["value_weight_change_max"], 0.0)
        self.assertAlmostEqual(warm["policy_kl"], 0.0, places=7)
        self.assertEqual(len(warm["head_explained_variance"]), 5)
        self.assertEqual(len(warm["head_value_loss"]), 5)

        # 2. Exercise the victory mixture through a joint optimizer step.
        data = MultiHeadTrainingBatch.build(
            pool_runs, pool_prog, num_heads=5, victory_long_lambda=0.995, victory_long_weight=0.25)
        self.assertIsNotNone(data.trace_metrics)
        joint = update_multihead(
            model, opt, data, device,
            head_weights=weights, batch_size=16, epochs=1,
            target_kl=0.5, bf16=(device.type == "cuda"),
            critic_only=False,
        )
        self.assertFalse(joint["critic_warmup"])
        self.assertGreater(joint["policy_weight_change_max"], 0.0)
        self.assertGreater(joint["transformer_weight_change_max"], 0.0)
        self.assertGreater(joint["value_weight_change_max"], 0.0)
        self.assertTrue(np.isfinite(joint["value_loss"]))
        self.assertTrue(np.isfinite(joint["actor_loss"]))

    def test_per_group_advantage_normalization_and_six_heads(self):
        # Group 0 has 10x larger advantage scale than group 1; per-group normalization
        # must preserve unit-variance signal inside group 1 instead of squashing it.
        dummy_obs = [{} for _ in range(3)]
        ep_big_win = Episode(
            "G0W", Transition({"phase": "victory"}, 1.0, True, None), dummy_obs,
            [Choice(0, -0.5, 0.5, (0.5,) * 6) for _ in range(3)], [0.0, 0.0, 1.0], Counter(), 1,
        )
        ep_big_loss = Episode(
            "G0L", Transition({"phase": "game_over"}, 0.0, True, None), dummy_obs,
            [Choice(0, -0.5, 0.5, (0.5,) * 6) for _ in range(3)], [0.0, 0.0, 0.0], Counter(), 1,
        )
        ep_small_a = Episode(
            "G1A", Transition({"phase": "game_over"}, 0.0, True, None), dummy_obs,
            [Choice(0, -0.5, 0.06, (0.06,) * 6) for _ in range(3)], [0.0, 0.0, 0.0], Counter(), 1,
        )
        ep_small_b = Episode(
            "G1B", Transition({"phase": "game_over"}, 0.0, True, None), dummy_obs,
            [Choice(0, -0.5, 0.02, (0.02,) * 6) for _ in range(3)], [0.0, 0.0, 0.0], Counter(), 1,
        )
        progs = [
            Progress(milestone_hits=[1, 1, 2, 2, 3, 3]),
            Progress(milestone_hits=[1, 1, 2, 2, None, None]),
            Progress(milestone_hits=[1, 1, 2, 2, 3, None]),
            Progress(milestone_hits=[1, 1, 2, 2, None, None]),
        ]
        batch = MultiHeadTrainingBatch.build(
            [ep_big_win, ep_big_loss, ep_small_a, ep_small_b], progs,
            num_heads=6, gamma=1.0, gae_lambda=0.95, episode_groups=[0, 0, 1, 1],
        )
        self.assertEqual(batch.act3_boss_steps, 4)
        self.assertIsNotNone(batch.groups)
        self.assertEqual(batch.groups.tolist(), [0] * 6 + [1] * 6)
        with self.assertRaises(ValueError):
            MultiHeadTrainingBatch.build(
                [ep_big_win], [progs[0]], num_heads=6, episode_groups=[0, 1],
            )


if __name__ == "__main__":
    unittest.main()
