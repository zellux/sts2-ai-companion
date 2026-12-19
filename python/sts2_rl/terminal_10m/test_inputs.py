"""Check actual token positions and training resume across the 7E boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import checkpoint
from .model import RunTransformer
from .observation import RunEncoder, collate
from .test_env import combat_state, run_state


def examples(target="Myself"):
    card = dict(kind="TheBomb", card_type="Skill", target_type=target, id=42, keywords=["Eternal"])
    shop = run_state("shop", [dict(type="buy_card", card=card), dict(type="buy_potion", kind="PotionShapedRock")])
    battle = combat_state()
    c = battle["combat"]
    c.update(hand=[card], relics=[], draw_pile=["TheBomb", "Bash"])
    c["player"]["powers"] = [["PrepTime", 2]]
    c["actions"] += [dict(type="play", slot=0, preview={"damage": 0, "block": 0}), dict(type="choose_pick", card=card)]
    for s in (shop, battle):
        s.update(deck=[card], relic_display=[])
    return shop, battle


class InputTests(unittest.TestCase):
    def test_aliases_and_entities(self):
        for f6 in (False, True):
            enc = RunEncoder(f6=f6, inputs_v2=True)
            p = enc.combat.protocol
            self.assertEqual(p.card_to_idx["DefendIronclad"], 31)
            bomb = p.card_to_idx["TheBomb"]
            self.assertGreater(bomb, 1)
            for target in ("Self", "Self_", "Myself"):
                shop, battle = map(enc.encode, examples(target))
                self.assertEqual(shop["action"].ids[0][0], bomb)
                self.assertGreater(shop["action"].ids[2][1], 1)
                self.assertEqual(battle["hand"].ids[0][0], bomb)
                np.testing.assert_array_equal(battle["action"].ids[0], [0, bomb, bomb])
                np.testing.assert_array_equal(battle["hand"].features[0, [20, 22, -2]], [0, 1, 1])
                np.testing.assert_array_equal(battle["action"].features[1:, [33, 35]], [[0, 1], [0, 1]])
                self.assertAlmostEqual(battle["combat"].features[0, -len(enc.inputs.powers)
                                       + enc.inputs.powers["PrepTime"]], 0.2)
            _, state = examples("future")
            self.assertEqual(enc.encode(state)["hand"].features[0, 20], 1)
            state["combat"].update(hand=[], actions=[{"type": "end"}])
            collate([enc.encode(state), battle, shop], torch.device("cpu"))

    def test_resume(self):
        device = torch.device("cpu")
        old = RunEncoder(f6=True, inputs_v2=False)
        new = RunEncoder(f6=True)

        def setup(enc):
            net = RunTransformer(enc, width=16, layers=1, heads=2)
            return net, torch.optim.AdamW(net.parameters())

        net, opt = setup(old)
        batch = collate(list(map(old.encode, examples())), device)
        policy, value = net(batch)
        (policy.probs[:, 0].sum() + value.sum()).backward()
        opt.step()
        expected, values = net(batch)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            checkpoint.save(path, net, opt, device, next_seed=8, updates=1, settings={"arm": "F6"})
            model, adam = setup(new)
            self.assertEqual(checkpoint.load(path, model, adam, device)[:2], (8, 1))
            actual, v = model(collate(list(map(new.encode, examples())), device))
            torch.testing.assert_close(expected.probs, actual.probs)
            torch.testing.assert_close(values, v)
            for key, i in (("hand", 20), ("action", 33)):
                w = model.projections[key].weight
                for x in (w, adam.state[w]["exp_avg"], adam.state[w]["exp_avg_sq"]):
                    self.assertTrue(torch.equal(x[:, i], x[:, i+2]))
            (actual.probs[:, 0].sum() + v.sum()).backward()
            adam.step()
            path = Path(tmp) / "new.pt"
            checkpoint.save(path, model, adam, device, next_seed=16, updates=2, settings={"arm": "F6"})
            resumed, opt = setup(new)
            checkpoint.load(path, resumed, opt, device)
            for a, b in zip(model.parameters(), resumed.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_visible_macro_and_target_extensions(self):
        enc = RunEncoder(f6=True)
        actions = [dict(type="event_option", event_id=name) for name in enc.inputs.events]
        state = run_state("event", actions)
        offset = enc.base_action_dim + 3
        features = enc.encode(state)["action"].features
        np.testing.assert_array_equal(features[:, offset:offset + len(actions)], np.eye(len(actions)))
        _, battle = examples("AnyPlayer")
        obs = enc.encode(battle)
        self.assertEqual(obs["hand"].features[0, -3], 1)
        self.assertEqual(obs["action"].features[1, enc.base_action_dim], 1)
        state = run_state("rewards", [
            dict(type="claim_reward", reward_index=1, reward_kind="special_card"),
            dict(type="skip_reward", reward_index=1, reward_kind="other"),
            dict(type="skip_reward", reward_index=2, reward_kind="other"),
        ])
        np.testing.assert_array_equal(enc.encode(state)["action"].features[:, -2], [0, 1, 0])
