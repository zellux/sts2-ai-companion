"""The optional card text describes rules without resolving combat conditions."""
import unittest

import torch

from combat import Combat
from .model import RunTransformer
from .observation import RunEncoder, collate
from .printed_attacks import ATTACKS, RULES
from .test_env import run_state


class PrintedTests(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(len(ATTACKS), 36)
        for attack in ATTACKS.values():
            self.assertIn(attack.rule, ("", *RULES))
        self.assertEqual(ATTACKS["Spite"].features(1)[2:4], (1/3, 1.))
        self.assertEqual(ATTACKS["Dismantle"].features(0)[2:4], (1/3, 2/3))
        self.assertEqual(ATTACKS["BodySlam"].rule, "owner_block")
        self.assertEqual(ATTACKS["Whirlwind"].features(1)[2], 0)

    def test_no_preview_and_shared_gradient(self):
        encoder = RunEncoder(f6=True)
        model = RunTransformer(encoder, width=32, layers=1, heads=4, num_value_heads=5,
                               damage_head=True, printed_attacks=True)
        with Combat() as engine:
            combat = engine.reset(1, "SHRINKER_BEETLE_WEAK", deck=["TwinStrike+"], no_relic=True)
        index = next(i for i, a in enumerate(combat["actions"]) if a["type"] == "play")
        for item in (combat["hand"][0], combat["actions"][index]):
            item["preview"].update(damage=999, repeat=3)
        state = dict(run_state("combat"), combat=combat)
        batch = collate([encoder.encode(state)], torch.device("cpu"))
        _, _, effects = model(batch, chosen=torch.tensor([index]))
        effects.square().sum().backward()
        self.assertGreater(model.printed.weight.grad.abs().sum(), 0)
        with torch.no_grad():
            model.printed.weight.copy_(torch.eye(32, 18))
        for group, pos in (("hand", 0), ("turn_hand", 0), ("action", index)):
            values = model.printed(group, batch[group])[0, pos]
            torch.testing.assert_close(values[:3], torch.tensor([1., 7/20, 2/3]))
        end = next(i for i, a in enumerate(combat["actions"]) if a["type"] == "end")
        self.assertFalse(model.printed("action", batch["action"])[0, end].any())
