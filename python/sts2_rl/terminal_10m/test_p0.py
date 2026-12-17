from copy import deepcopy
import unittest

import torch

from .curriculum import MULTI_HEAD
from .migrate_p0 import expand
from .model import RunTransformer
from .observation import RunEncoder, collate
from .p0 import EXTRA
from .rollout_pool import ParallelCurriculumPool
from .test_env import combat_state, run_state


def examples():
    combat = combat_state()
    c = combat["combat"]
    c["player"]["powers"] = [["OneTwoPunch", 1]]
    c["enemies"] = [
        dict(
            id=1,
            hp=70,
            max_hp=150,
            block=0,
            intents=[],
            wither_cards_left=2,
            powers=[["WitheringPresence", 6], ["Plow", 150], ["Poison", 4]],
        )
    ]
    c["hand"] = [dict(id=1, kind="DefendIronclad", bound=True, cost=1, card_type="Skill")]
    c["actions"].insert(0, dict(type="play", card_id=1, slot=0, target=None))
    card = dict(kind="Armaments", card_type="Skill", cost=1, base_gains_block=True)
    reward = run_state(
        "rewards",
        [
            dict(type="pick_card", card=card, reward_index=0, card_index=0),
            dict(type="skip_reward", reward_kind="card", reward_index=0),
        ],
    )
    return [combat, reward]


class P0Tests(unittest.TestCase):
    def test_features(self):
        a, b = map(RunEncoder(p0=True).encode, examples())
        self.assertAlmostEqual(a["enemy"].features[0, -5], 2 / 6)
        self.assertAlmostEqual(a["enemy"].features[0, -4], 0.75)
        self.assertAlmostEqual(a["enemy"].features[0, -1], 0.4)
        self.assertAlmostEqual(a["combat"].features[0, -5], 0.1)
        self.assertEqual(a["hand"].features[0, -1], 1)
        self.assertEqual(a["action"].features[:, -2:].tolist(), [[1, 0], [0, 0]])
        self.assertEqual(b["action"].features[:, -2:].tolist(), [[0, 1], [0, 0]])

    def test_weights_and_adam(self):
        torch.manual_seed(51)
        a, b = RunEncoder(), RunEncoder(p0=True)
        old, new = [
            RunTransformer(x, width=32, layers=1, heads=4, num_value_heads=5, value_logits=True)
            for x in (a, b)
        ]
        opt = torch.optim.AdamW(old.parameters())
        for param in old.parameters():
            param.grad = torch.randn_like(param)
        opt.step()
        payload = dict(model=old.state_dict(), optimizer=deepcopy(opt.state_dict()))
        expand(payload, old, new)
        resumed = torch.optim.AdamW(new.parameters())
        resumed.load_state_dict(payload["optimizer"])
        for name, size in EXTRA.items():
            off = a.groups[name][0]
            before, after = old.projections[name].weight, new.projections[name].weight
            for key in ("exp_avg", "exp_avg_sq"):
                x = resumed.state[after][key]
                self.assertEqual(int(x[:, off : off + size].count_nonzero()), 0)
                torch.testing.assert_close(
                    torch.cat((x[:, :off], x[:, off + size :]), 1), opt.state[before][key]
                )
        p, v = old(collate(list(map(a.encode, examples())), "cpu"))
        q, w = new(collate(list(map(b.encode, examples())), "cpu"))
        torch.testing.assert_close(p.probs, q.probs)
        torch.testing.assert_close(v, w)
        (-q.logits[:, 0].mean() + w.mean()).backward()
        for name, size in EXTRA.items():
            off = a.groups[name][0]
            self.assertGreater(float(new.projections[name].weight.grad[:, off : off + size].norm()), 0)
        resumed.step()

    def test_pool(self):
        enc = RunEncoder(p0=True)
        model = RunTransformer(enc, width=32, layers=1, heads=4, num_value_heads=5, value_logits=True)
        with ParallelCurriculumPool(1, 1, max_steps=30, p0=True) as pool:
            runs, _ = pool.collect(
                ["F5PLAYER0"], {"F5PLAYER0": MULTI_HEAD}, model, torch.device("cpu"), greedy=True
            )
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0].choices)
