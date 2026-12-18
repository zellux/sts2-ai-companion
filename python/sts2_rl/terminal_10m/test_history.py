import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from combat import Combat
from . import checkpoint, history
from .curriculum import CurriculumEnv, MULTI_HEAD
from .learning import MultiHeadTrainingBatch, policy_episodes, update_multihead
from .model import RunTransformer
from .observation import RunEncoder, Tokens
from .rollout_pool import ParallelCurriculumPool


class HistoryTests(unittest.TestCase):
    def test_migrate_f5(self):
        old = RunTransformer(RunEncoder(), width=32, layers=1, heads=4, num_value_heads=5)
        new = RunTransformer(RunEncoder(history=True), width=32, layers=1, heads=4, num_value_heads=5)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "initial.pt"
            torch.save(dict(format_version=1, settings=dict(arm="F5"), model=old.state_dict()), path)
            checkpoint.load_weights(path, new)
        for key, tensor in old.state_dict().items():
            if key == "token_types":
                for i, group in enumerate(old.groups):
                    torch.testing.assert_close(tensor[i], new.token_types[list(new.groups).index(group)])
            else:
                torch.testing.assert_close(tensor, new.state_dict()[key])

    def test_real_damage_caps_and_window(self):
        with Combat() as engine:
            for encounter, expected in ((7, [1, 6]), (20, [1, 1])):
                state = dict(phase="combat", combat=engine.reset(1, encounter))
                for damage in expected:
                    c = state["combat"]
                    index = next(i for i, a in enumerate(c["actions"])
                                 if a.get("target") == 1 and c["hand"][a["slot"]]["kind"] == "StrikeIronclad")
                    self.assertEqual(c["actions"][index]["preview"]["damage"], 6)
                    successor = dict(phase="combat", combat=engine.step(index))
                    actions = Tokens(np.zeros((len(c["actions"]), 14)), (np.arange(len(c["actions"])),) * 3)
                    past = history.tokens(state)[0].copy()
                    y = history.advance(state, index, successor, actions)
                    self.assertEqual(y[0] * 20, damage)
                    np.testing.assert_array_equal(history.tokens(state)[0], past)
                    state = successor
                self.assertEqual(len(state["_events"]), 2)
                state["_events"] *= 20
                tail = dict(phase="combat", combat=state["combat"])
                history.advance(state, index, tail, actions)
                rows, _ = history.tokens(tail)
                self.assertEqual(len(rows), history.WINDOW + 1)
                self.assertTrue(np.all(np.diff(rows[1:, 1]) < 0))
                end = dict(phase="rewards")
                self.assertIsNone(history.advance(state, index, end, actions))
                self.assertEqual(len(history.tokens(end)[0]), 0)

    def test_parallel_labels_masks_and_update(self):
        torch.manual_seed(99)
        device = torch.device("cpu")
        encoder = RunEncoder(history=True, raw_cards=True)
        model = RunTransformer(encoder, width=32, layers=1, heads=4, num_value_heads=5, value_logits=True)
        seeds = ["S6TRB30", "S6TRB31"]
        targets = dict.fromkeys(seeds, MULTI_HEAD)
        with Combat() as engine:
            env = CurriculumEnv(engine, 32, targets, {})
            serial = policy_episodes([env], encoder, seeds, model, device, greedy=True)
        with ParallelCurriculumPool(1, 2, 32, history=True, raw_cards=True) as pool:
            runs, progress = pool.collect(seeds, targets, model, device, greedy=True)
        for a, b in zip(serial, runs, strict=True):
            self.assertEqual([c.outcome for c in a.choices], [c.outcome for c in b.choices])
            self.assertEqual([c.action for c in a.choices], [c.action for c in b.choices])
            for x, y in zip(a.observations, b.observations, strict=True):
                np.testing.assert_array_equal(x["history"].features, y["history"].features)
                self.assertFalse(x["hand"].features[:, 3:13].any())
                self.assertFalse(x["action"].features[:, 13:26].any())
        data = MultiHeadTrainingBatch.build(runs, progress, num_heads=5)
        n = np.isfinite(data.outcomes).all(1).sum()
        self.assertGreater(n, 0)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        previous = model.effect_head.weight.detach().clone()
        for weight in (0, 0.1):
            metrics = update_multihead(model, opt, data, device, head_weights=[0.2] * 5, aux_coef=weight,
                                       batch_size=32, epochs=1, target_kl=None)
            self.assertEqual(torch.equal(previous, model.effect_head.weight), weight == 0)
        self.assertEqual(metrics["aux_samples"], n)
        self.assertGreater(metrics["aux_loss"], 0)
