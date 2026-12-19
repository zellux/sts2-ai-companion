"""The optional card text describes rules without resolving combat conditions."""
import unittest

import torch

from combat import Combat
from .model import RunTransformer
from .observation import RunEncoder, collate
from .printed_attacks import ATTACKS, RULES, BLOCKS, BLOCK_FLAGS, ATTACK_WIDTH, PrintedAttacks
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

    def test_printed_block(self):
        encoder = RunEncoder(f6=True)
        lookup = PrintedAttacks(encoder, 32)
        for block in BLOCKS.values():
            self.assertTrue(set(block.flags).issubset(BLOCK_FLAGS))
        def row(kind, upgraded):
            return lookup.table[encoder.combat.protocol.card_to_idx[kind], upgraded]
        self.assertEqual(lookup.table.size(-1), 32)
        self.assertAlmostEqual(row("DefendIronclad", 1)[ATTACK_WIDTH].item(), 8/20)
        self.assertFalse(row("DefendIronclad", 1)[:ATTACK_WIDTH].any())
        wave = row("IronWave", 1)
        torch.testing.assert_close(wave[[1, 2, ATTACK_WIDTH]], torch.tensor([7/20, 1/3, 7/20]))
        torch.testing.assert_close(row("ExpectAFight", 1)[18:20], torch.tensor([16/20, 8/10]))
        self.assertEqual(row("EvilEye", 0)[22:24].tolist(), [1., 1.])
        self.assertEqual(row("Rage", 1)[22].item(), 0.)
        self.assertFalse(row("BodySlam", 1)[ATTACK_WIDTH:].any())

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
            model.printed.weight.copy_(torch.eye(32, model.printed.weight.size(1)))
        for group, pos in (("hand", 0), ("turn_hand", 0), ("action", index)):
            values = model.printed(group, batch[group])[0, pos]
            torch.testing.assert_close(values[:3], torch.tensor([1., 7/20, 2/3]))
        end = next(i for i, a in enumerate(combat["actions"]) if a["type"] == "end")
        self.assertFalse(model.printed("action", batch["action"])[0, end].any())
