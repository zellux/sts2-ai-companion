from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
import os
import unittest

import torch

from combat import Combat
from .curriculum import ARRIVE_ACT2, BOSS_ACT1, BOSS_ACT2, CurriculumEnv, training_prefix
from .learning import TrainingBatch, policy_episodes, update
from .model import RunTransformer
from .observation import RunEncoder
from .rollout_pool import ParallelCurriculumPool


def _device() -> torch.device:
    return torch.device(os.environ.get("STS2_TERMINAL_TEST_DEVICE", "cpu"))


class RolloutPoolTests(unittest.TestCase):
    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            ParallelCurriculumPool(0, 2)
        with self.assertRaises(ValueError):
            ParallelCurriculumPool(2, 0)
        with self.assertRaises(ValueError):
            ParallelCurriculumPool(2, 2, 0)

    def test_greedy_parity_with_serial_policy_episodes(self):
        device = _device()
        torch.manual_seed(123)
        encoder = RunEncoder()
        model = RunTransformer(encoder, width=64, layers=2, heads=4).to(device)
        seeds = ["S6TRB10", "S6TRB11", "S6TRB12", "S6TRB13", "S6TRB14"]
        targets = {
            "S6TRB10": BOSS_ACT1,
            "S6TRB11": ARRIVE_ACT2,
            "S6TRB12": BOSS_ACT2,
            "S6TRB13": BOSS_ACT1,
            "S6TRB14": ARRIVE_ACT2,
        }

        with ExitStack() as stack:
            engines = [stack.enter_context(Combat()) for _ in range(2)]
            records = {}
            envs = [CurriculumEnv(e, 40, targets, records) for e in engines]
            serial_runs = policy_episodes(envs, encoder, seeds, model, device, greedy=True)
            serial_progress = [records[s] for s in seeds]

        with ParallelCurriculumPool(procs=2, engines_per_proc=2, max_steps=40) as pool:
            pool_runs, pool_progress = pool.collect(seeds, targets, model, device, greedy=True)

        self.assertEqual(len(pool_runs), len(serial_runs))
        for sr, pr, sp, pp in zip(serial_runs, pool_runs, serial_progress, pool_progress, strict=True):
            self.assertEqual(asdict(pr.end)["terminated"], asdict(sr.end)["terminated"])
            self.assertEqual(pr.end.truncation, sr.end.truncation)
            self.assertEqual(pr.summary()["steps"], sr.summary()["steps"])
            self.assertEqual(pr.summary()["phases"], sr.summary()["phases"])
            self.assertEqual(pr.summary()["combat_exits"], sr.summary()["combat_exits"])
            self.assertEqual(pr.summary()["floor"], sr.summary()["floor"])
            self.assertEqual(pr.summary()["phase"], sr.summary()["phase"])
            self.assertEqual(pr.rewards, sr.rewards)
            self.assertEqual([c.action for c in pr.choices], [c.action for c in sr.choices])
            self.assertEqual(asdict(pp), asdict(sp))
            if sr.bootstrap is None:
                self.assertIsNone(pr.bootstrap)
            else:
                self.assertIsNotNone(pr.bootstrap)
                self.assertAlmostEqual(pr.bootstrap, sr.bootstrap, places=5)
            self.assertEqual(len(training_prefix(pr, pp).choices), len(training_prefix(sr, sp).choices))

    def test_step_limit_bootstrap_and_bf16_update(self):
        device = _device()
        torch.manual_seed(7)
        encoder = RunEncoder()
        model = RunTransformer(encoder, width=64, layers=2, heads=4).to(device)
        seeds = ["S6TRB20", "S6TRB21", "S6TRB22"]
        targets = {s: BOSS_ACT1 for s in seeds}

        with ParallelCurriculumPool(procs=2, engines_per_proc=2, max_steps=6) as pool:
            runs, progress = pool.collect(seeds, targets, model, device, bf16=(device.type == "cuda"))

        self.assertEqual(len(runs), 3)
        for r in runs:
            self.assertEqual(r.end.truncation, "step_limit")
            self.assertIsNotNone(r.bootstrap)

        prefixes = [training_prefix(r, p) for r, p in zip(runs, progress, strict=True)]
        data = TrainingBatch.build(prefixes, ppo=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(device.type == "cuda"))
        metrics = update(
            model, opt, data, device, batch_size=8, epochs=1, ppo=True,
            entropy_coef=0.0, target_kl=0.1, bf16=(device.type == "cuda"),
        )
        self.assertGreater(metrics["optimizer_steps"], 0)
        self.assertIn("policy_kl", metrics)


if __name__ == "__main__":
    unittest.main()
