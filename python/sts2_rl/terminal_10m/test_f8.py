import unittest

import torch

from .model import RunTransformer
from .observation import RunEncoder, collate
from .relic_inputs import display_features
from .test_env import run_state


class RelicTests(unittest.TestCase):
    def test_visible_zero_and_unknown_are_different(self):
        raw = [[0, "Active", False], [None, "Disabled", True]]
        self.assertEqual(display_features(dict(relic_display=raw), 2).tolist(),
                         [[1, 0, 1, 0, 0], [0, 0, 0, 1, 1]])
        with self.assertRaises(ValueError):
            display_features(dict(relic_display=raw), 1)

    def test_macro_upgrades_and_shared_block(self):
        enc = RunEncoder(f6=True, f8=True)
        model = RunTransformer(enc, width=36, heads=4, layers=1, printed_attacks="numeric_v1")
        actions = [dict(type="pick_card", card=dict(kind="IronWave", upgraded=u)) for u in (0, 1)]
        actions.append(dict(type="buy_relic", kind="Anchor"))
        state = dict(run_state("shop", actions), relics=[dict(kind="Anchor")],
                     relic_display=[[2, "Active", False]])
        batch = collate([enc.encode(state)], torch.device("cpu"))
        with torch.no_grad():
            model.printed.weight.copy_(torch.eye(36))
            idx = enc.combat.protocol.relic_to_idx["Anchor"]
            model.relic_inputs.shared[idx, 18] = .5
        cards = model.printed("action", batch["action"])
        torch.testing.assert_close(cards[0, :, 18], torch.tensor([.25, .35, 0.]))
        for name, slot in (("action", 1), ("relic", 0)):
            result = model.relic_inputs(batch[name].ids[slot], None, model.printed.weight)
            self.assertEqual(result[0, -1, 18].item(), .5)
        model(batch)[0].logits.sum().backward()
        self.assertGreater(model.relic_inputs.weight.grad.abs().sum(), 0)
