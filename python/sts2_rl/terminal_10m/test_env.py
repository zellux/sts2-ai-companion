from copy import deepcopy
import unittest
from unittest.mock import Mock

import numpy as np

from combat import Combat

from .env import FullRunEnv, TrainingSeeds
from .evaluate import load_split
from .observation import RunEncoder, collate


def run_state(phase: str, actions: list | None = None) -> dict:
    return {"phase": phase, "actions": actions or [], "act_index": 0, "act_floor": 0,
            "total_floor": 0, "hp": 80, "max_hp": 80, "gold": 99, "deck": [],
            "relics": [], "potions": []}


def combat_state() -> dict:
    state = run_state("combat")
    state["combat"] = {
        "actions": [{"type": "end"}],
        "player": {"hp": 80, "max_hp": 80, "block": 0},
        "round": 1, "energy": 3, "draw_count": 3, "discard_count": 0, "exhaust_count": 0,
        "hand": [], "enemies": [], "relics": ["BurningBlood"], "potions": [],
        "draw_pile": ["Bash", "DefendIronclad", "StrikeIronclad"],
    }
    return state


class FullRunEnvTests(unittest.TestCase):
    def test_only_explicit_victory_earns_reward(self):
        engine = Mock(spec=Combat)
        engine.run_reset.return_value = run_state("ancient", [{"type": "proceed"}])
        engine.run_step.side_effect = [
            combat_state(),
            run_state("rewards", [{"type": "proceed"}]),
            dict(run_state("map", [{"type": "proceed"}]), act_index=3),
            run_state("victory"),
        ]
        env = FullRunEnv(engine, max_steps=4)
        self.assertFalse(env.reset("S6TR0").done)
        with self.assertRaises(ValueError):
            env.step(-1)
        with self.assertRaises(ValueError):
            env.step(1)
        engine.run_step.assert_not_called()
        for _ in range(3):
            result = env.step(0)
            self.assertEqual(result.reward, 0)
            self.assertFalse(result.done)
        result = env.step(0)
        self.assertEqual(result.reward, 1)
        self.assertTrue(result.terminated)
        self.assertIsNone(result.truncation)

    def test_loss_and_truncation_are_distinct(self):
        engine = Mock(spec=Combat)
        engine.run_reset.return_value = combat_state()
        for phase, terminated, reason in [
            ("game_over", True, None), ("stopped", False, "stopped"),
            ("unsupported", False, "unsupported"), ("map", False, "step_limit"),
        ]:
            with self.subTest(phase=phase):
                engine.run_step.return_value = run_state(phase, [{"type": "proceed"}])
                env = FullRunEnv(engine, max_steps=1)
                env.reset("S6TR0")
                result = env.step(0)
                self.assertTrue(result.done)
                self.assertEqual(result.reward, 0)
                self.assertEqual(result.terminated, terminated)
                self.assertEqual(result.truncation, reason)

    def test_training_seeds_are_bounded_and_disjoint(self):
        seeds = TrainingSeeds()
        self.assertFalse({seeds.at(i).casefold() for i in range(seeds.count)} & seeds.held_out)
        for offset in (-1, seeds.count):
            with self.assertRaises(ValueError):
                seeds.at(offset)

    def test_extended_training_seeds_stay_disjoint_from_held_out(self):
        ext = TrainingSeeds(prefix="S6TRB", unbounded=True)
        self.assertEqual(ext.at(0), "S6TRB0")
        self.assertEqual(ext.at(250000), "S6TRB250000")
        with self.assertRaises(ValueError):
            ext.at(-1)
        with self.assertRaises(ValueError):
            TrainingSeeds(prefix="T10A0H", unbounded=True)


    def test_a0_milestone_split_is_fresh_and_outside_training_namespace(self):
        seeds, target = load_split("milestone")
        training = TrainingSeeds()
        self.assertEqual((len(seeds), target), (100, 20))
        self.assertEqual(len(set(seeds)), 100)
        self.assertTrue(all(not seed.casefold().startswith(training.prefix.casefold()) for seed in seeds))
        self.assertFalse({seed.casefold() for seed in seeds} & training.held_out)


class ObservationTests(unittest.TestCase):
    def test_candidate_groups_grow_past_teacher_limits(self):
        encoder = RunEncoder()
        macro = encoder.encode(run_state("map", [{"type": "proceed"}] * 70))
        state = combat_state()
        state["combat"]["actions"] *= 66
        combat = encoder.encode(state)
        batch = collate([macro, combat], "cpu")
        self.assertEqual(batch["action"].mask.sum(1).tolist(), [70, 66])
        self.assertEqual(batch["combat"].mask.sum(1).tolist(), [0, 1])

    def test_pile_order_and_unrecognized_fields_do_not_leak(self):
        encoder = RunEncoder()
        state = combat_state()
        baseline = encoder.encode(state)
        changed = deepcopy(state)
        changed["snapshot_id"] = 999
        changed["seed"] = "unused"
        changed["combat"]["rng"] = 1234
        changed["combat"]["draw_pile"].reverse()
        new = encoder.encode(changed)
        for name in baseline:
            np.testing.assert_array_equal(new[name].features, baseline[name].features)
            for later, earlier in zip(new[name].ids, baseline[name].ids, strict=True):
                np.testing.assert_array_equal(later, earlier)
