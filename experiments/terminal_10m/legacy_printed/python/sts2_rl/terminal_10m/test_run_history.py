"""Run memory boundaries, causality and worker transport."""
import unittest

import numpy as np
import torch

from combat import Combat
from . import run_history
from .curriculum import CurriculumEnv, MULTI_HEAD
from .learning import policy_episodes
from .model import RunTransformer
from .observation import RunEncoder
from .rollout_pool import ParallelCurriculumPool
from .test_env import run_state


class RunHistoryTests(unittest.TestCase):
    def test_event_age_and_healing(self):
        event = run_state("event", [dict(type="event_option", event_id="Wongo", index=2)])
        state = run_state("combat")
        run_history.advance(event, 0, state)
        self.assertEqual(len(run_history.tokens(event)[0]), 0)
        self.assertEqual(len(run_history.tokens(state)[0]), 1)
        end = dict(run_state("map"), total_floor=2, hp=76, _combat_hp_lost=10)
        run_history.advance(state, 0, end)
        self.assertEqual(end["_event_choices"][0]["option"], 2)
        self.assertEqual(end["_fights"][0]["hp_delta"], -4)
        self.assertEqual(end["_fights"][0]["hp_lost"], 10)
        rows, ids = run_history.tokens(end)
        np.testing.assert_allclose(rows[0, 4:6], [2/51, 1/30])
        self.assertTrue(ids[1][0])
        end["_event_choices"] *= 20
        end["_fights"] *= 10
        self.assertEqual(len(run_history.tokens(end)[0]), 21)
        self.assertEqual(len(end["_event_choices"]), 20)

    def test_serial_and_packed(self):
        torch.manual_seed(42)
        device = torch.device("cpu")
        encoder = RunEncoder(f6=True, remember_run=True)
        model = RunTransformer(encoder, width=32, layers=1, heads=4, num_value_heads=5, value_logits=True)
        seeds = ["F6CHECK10", "F6CHECK11"]
        targets = dict.fromkeys(seeds, MULTI_HEAD)
        with Combat(trace_run_damage=True) as engine:
            env = CurriculumEnv(engine, 80, targets, {})
            serial = policy_episodes([env], encoder, seeds, model, device, greedy=True)
        with ParallelCurriculumPool(1, 2, 80, f6=True, remember_run=True) as pool:
            runs, _ = pool.collect(seeds, targets, model, device, greedy=True, packed=True)
        self.assertTrue(any(ep.summary()["fights"] for ep in serial))
        for a, b in zip(serial, runs, strict=True):
            for key in ("event_choices", "fights"):
                self.assertEqual(a.summary()[key], b.summary()[key])
            self.assertEqual(len(a.observations[0]["run_history"].features), 0)
            for x, y in zip(a.observations, b.observations, strict=True):
                np.testing.assert_array_equal(x["run_history"].features, y["run_history"].features)
                np.testing.assert_array_equal(x["run_history"].ids, y["run_history"].ids)
