"""F6 turn boundaries, causality, and batched rollout parity."""
import unittest

import numpy as np
import torch

from combat import Combat
from . import history
from .curriculum import CurriculumEnv, MULTI_HEAD
from .learning import MultiHeadTrainingBatch, policy_episodes, update_multihead
from .model import RunTransformer
from .observation import RunEncoder
from .rollout_pool import ParallelCurriculumPool
from .test_env import run_state


class TurnTests(unittest.TestCase):
    def test_twin_strike_keeps_upgrade_but_masks_damage_and_hits(self):
        encoder = RunEncoder(f6=True)
        with Combat() as engine:
            combat = engine.reset(1, "SHRINKER_BEETLE_WEAK", deck=["TwinStrike+"], no_relic=True)
        state = dict(run_state("combat"), combat=combat)
        index = next(i for i, a in enumerate(combat["actions"]) if a["type"] == "play")
        play = combat["actions"][index]
        self.assertEqual(play["preview"]["repeat"], 2)
        self.assertGreater(play["preview"]["damage"], 0)
        before = encoder.encode(state)
        self.assertEqual(before["hand"].features[0, 2], 1)
        self.assertEqual(before["action"].features[index, 10], 1)
        self.assertFalse(before["hand"].features[0, 3:13].any())
        self.assertFalse(before["action"].features[index, 13:26].any())
        for item in (combat["hand"][0], play):
            item["preview"].update(damage=999, repeat=3)
        after = encoder.encode(state)
        for group in ("hand", "action", "turn_hand"):
            np.testing.assert_array_equal(before[group].features, after[group].features)

    def test_opening_hand_and_enemy_resolution(self):
        encoder = RunEncoder(f6=True)
        with Combat() as engine:
            state = dict(run_state("combat"), combat=engine.reset(1, 7))
            opening = encoder.encode(state)
            for kind in ("play", "end"):
                obs = encoder.encode(state)
                index = next(i for i, a in enumerate(state["combat"]["actions"]) if a["type"] == kind)
                nxt = dict(run_state("combat"), combat=engine.step(index))
                self.assertIsNone(encoder.advance(state, index, nxt, obs))
                state = nxt
            now = encoder.encode(state)
            self.assertEqual(len(opening["history"].features), 1)
            self.assertEqual(len(opening["turn_combat"].features), 1)
            self.assertEqual(len(obs["hand"].features), 4)
            np.testing.assert_array_equal(obs["turn_hand"].ids[0], opening["hand"].ids[0])
            self.assertFalse(now["turn_hand"].features[:, 8:18].any())
            np.testing.assert_array_equal(now["turn_hand"].ids[0][:5], opening["hand"].ids[0])
            np.testing.assert_array_equal(now["turn_hand"].ids[0][5:], now["hand"].ids[0])
            np.testing.assert_array_equal(now["turn_combat"].features[:, 2:5],
                                          [[0, 1, 0], [0, 1, 1], [1, 0, 0]])
            np.testing.assert_array_equal(now["turn_combat"].features[:, 5:],
                                          np.vstack([x["combat"].features for x in (opening, obs, now)]))
            enemy = now["turn_enemy"].features
            np.testing.assert_array_equal(enemy[enemy[:, 4] == 1, 5:], obs["enemy"].features)
            events = now["history"].features
            np.testing.assert_array_equal(events[:, -2:], [[1, 0], [0, 1], [0, 1]])
            self.assertLess(events[-1, 14], 0)
            self.assertEqual(events[-1, 13], 1)
            self.assertTrue(events[-1, 15] > 0)
            macro = run_state("map", [{"type": "proceed"}])
            encoder.advance(state, 0, macro, now)
            self.assertFalse(any(k.startswith("_") for k in macro))
            self.assertEqual(len(encoder.encode(macro)["turn_enemy"].features), 0)

    def test_old_turns_expire_and_fight_resets(self):
        encoder = RunEncoder(f6=True)
        with Combat() as engine:
            combat = engine.reset(1, 7)
        state = dict(run_state("combat"), combat=combat)
        end = next(i for i, a in enumerate(combat["actions"]) if a["type"] == "end")
        for _ in range(history.WINDOW + 2):
            nxt = dict(run_state("combat"), combat=dict(combat, round=state["combat"]["round"] + 1))
            encoder.advance(state, end, nxt, encoder.encode(state))
            state = nxt
        obs = encoder.encode(state)
        self.assertEqual(len(obs["history"].features), history.WINDOW + 1)
        self.assertEqual(len(obs["turn_combat"].features), history.WINDOW * 2 + 1)
        self.assertAlmostEqual(obs["turn_combat"].features[0, 0], (combat["round"] + 2) / 10)
        fresh = encoder.encode(dict(run_state("combat"), combat=combat))
        self.assertEqual(len(fresh["turn_combat"].features), 1)
        self.assertEqual(len(fresh["history"].features), 1)

    def test_pool_and_serial_match(self):
        torch.manual_seed(42)
        device = torch.device("cpu")
        encoder = RunEncoder(f6=True)
        model = RunTransformer(encoder, width=32, layers=1, heads=4, num_value_heads=5, value_logits=True)
        self.assertFalse(hasattr(model, "effect_head"))
        seeds = [f"F6CHECK{i}" for i in range(10, 18)]
        targets = dict.fromkeys(seeds, MULTI_HEAD)
        with Combat() as engine:
            env = CurriculumEnv(engine, 40, targets, {})
            serial = policy_episodes([env], encoder, seeds, model, device, greedy=True)
        with ParallelCurriculumPool(1, 8, 40, f6=True) as pool:
            runs, progress = pool.collect(seeds, targets, model, device, greedy=True, packed=True)
        self.assertIsNone(MultiHeadTrainingBatch.build(runs, progress, num_heads=5).outcomes)
        for a, b in zip(serial, runs, strict=True):
            self.assertEqual([c.action for c in a.choices], [c.action for c in b.choices])
            for x, y in zip(a.observations, b.observations, strict=True):
                for key in ("history", "turn_hand", "turn_combat", "turn_enemy"):
                    np.testing.assert_array_equal(x[key].features, y[key].features)
                    for left, right in zip(x[key].ids, y[key].ids, strict=True):
                        np.testing.assert_array_equal(left, right)

    def test_damage_labels_keep_ppo_targets(self):
        torch.manual_seed(42)
        encoder = RunEncoder(f6=True)
        model = RunTransformer(encoder, width=32, layers=1, heads=4, num_value_heads=5,
                               value_logits=True, damage_head=True)
        seeds = ["F6CHECK10", "F6CHECK11"]
        targets = dict.fromkeys(seeds, MULTI_HEAD)
        batches = []
        for trace in (False, True):
            with ParallelCurriculumPool(1, 2, 80, f6=True, trace_damage=trace) as pool:
                runs, progress = pool.collect(seeds, targets, model, torch.device("cpu"), greedy=True, packed=True)
            batches.append(MultiHeadTrainingBatch.build(runs, progress, num_heads=5, damage_head=trace))
        base, aux = batches
        for field in ("actions", "returns", "advantages", "masks", "old_values", "old_log_probs"):
            np.testing.assert_array_equal(getattr(base, field), getattr(aux, field))
        self.assertIsNone(base.outcomes)
        self.assertEqual(aux.outcomes.shape, (len(aux.actions), 4))
        self.assertTrue(np.isfinite(aux.outcomes).all(1).any())
        self.assertTrue(np.isnan(aux.outcomes).all(1).any())
        metrics = update_multihead(model, torch.optim.AdamW(model.parameters()), aux, torch.device("cpu"),
                                   head_weights=[0.2] * 5, aux_coef=0.01, batch_size=32, epochs=1, target_kl=None)
        parts = metrics["aux_losses"]
        self.assertEqual(set(parts), {"hp", "block", "hits", "lethal"})
        self.assertAlmostEqual(sum(parts.values()) / 4, metrics["aux_loss"], places=6)
        self.assertEqual(metrics["aux_samples"], np.isfinite(aux.outcomes).all(1).sum())

    def test_terminal_trace(self):
        combat = dict(actions=[dict(type="play", slot=0, target=2)], hand=[dict(card_type="Attack")],
                      enemies=[dict(id=2, hp=7)])
        hit = dict(receiver=2, blocked=3, hp_lost=4)
        self.assertIsNone(history.attack_outcome(combat, 0, {}, [hit]))
        self.assertEqual(history.attack_outcome(combat, 0, {}, [hit, hit, dict(hit, receiver=1)]),
                         (7 / 20, 6 / 10, 1., 1.))
