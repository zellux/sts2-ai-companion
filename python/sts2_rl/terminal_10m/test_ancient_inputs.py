"""Ancient contracts, worker parity and the explicit v5 to v6 fork."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import combat
from combat import Combat
from coach_f5 import macro_action
from . import checkpoint
from .ancient_inputs import AncientEncoder, OFFERS, PASSIVE, resolve, schema
from .curriculum import MULTI_HEAD
from .env import FullRunEnv
from .event_inputs import ROLES, SCALES
from .f7 import configure, preflight
from .input_guard import InputGuard
from .observation import collate
from .rollout_pool import ParallelCurriculumPool
from .test_visible_v5 import encoder, net


class AncientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.addClassCleanup(setattr, combat, "ENGINE", combat.ENGINE)
        cls.engine, _ = preflight()
        cls.out = Path(cls.tmp.name)
        cls.enc = AncientEncoder(guard=configure(cls.engine, cls.out))
        with Combat() as engine:
            env = FullRunEnv(engine)
            env.swap_potions = True
            cls.state = env.reset("NEOWQ2229").state
            cls.map_state = env.step(2).state
            cls.battle = env.step(0).state

    def test_inventory(self):
        root = Path(__file__).resolve().parents[3] / "third_party/spireborn/crates/sts2-core/src/content/ancients"
        ids = set()
        for path in root.glob("*.rs"):
            if path.stem not in ("mod", "test_ancient"):
                ids.update(re.findall(r'"([A-Z_0-9]+)"', path.read_text()))
        ids -= {"MASSIVE_SCROLL", "OPTION_POOL_3_LOCKED"}  # multiplayer and non-action
        self.assertFalse(OFFERS.keys() & PASSIVE)
        self.assertEqual({k.upper() for k in OFFERS.keys() | PASSIVE},
                         {k.replace("_", "") for k in ids})
        for kind in OFFERS.keys() | PASSIVE:
            with self.subTest(kind=kind):
                action = dict(type="ancient_option", index=0, relic_kind=kind)
                row = self.enc.encode(dict(self.state, actions=[action]))["action"]
                self.assertEqual(row.ids[1][0], self.enc.combat.protocol.relic_to_idx[kind])
                self.assertTrue(np.isfinite(row.features).all())

    def test_neow(self):
        old = encoder()
        self.assertEqual(old.groups, self.enc.groups)
        base = old.encode(self.state)["action"]
        token = self.enc.encode(self.state)["action"]
        i = next(i for i, a in enumerate(self.state["actions"]) if a["relic_kind"] == "NeowsSacrifice")
        self.assertEqual(token.ids[1][i], 223)
        for role, expected in (("get_card", 347), ("get_potion", 50)):
            j = self.enc.role_start + list(ROLES).index(role)
            self.assertEqual(token.ids[j][i], expected)
            self.assertEqual(base.ids[j][i], 0)
        for field in ("potions", "curse"):
            j = self.enc.scalar_start + list(SCALES).index(field)
            self.assertAlmostEqual(token.features[i, j], 1 / SCALES[field])
        # Small Capsule grants an unknown relic, not an identity from the future.
        self.assertEqual(token.ids[self.enc.role_start][1], 0)
        np.testing.assert_array_equal(token.features[0], base.features[0])
        live = [macro_action(dict(type="event", kind="", features=dict(relic_kind=a["relic_kind"])),
                             j, None, "ancient", event_offers=True)
                for j, a in enumerate(self.state["actions"])]
        other = self.enc.encode(dict(self.state, actions=live))["action"]
        np.testing.assert_array_equal(other.features, token.features)
        np.testing.assert_array_equal(other.ids, token.ids)

    def test_dynamic(self):
        self.assertEqual(resolve("SilkenTress", {"gold": 47}), {"pay": 47})
        self.assertEqual(resolve("TouchOfOrobas", self.state),
                         dict(give_relic="BurningBlood", get_relic="BlackBlood"))
        self.assertEqual(resolve("ArchaicTooth", self.state)["get_card"], "Break")
        deck = [dict(kind="StrikeIronclad", enchant=["TezcatarasEmber"]),
                dict(kind="DefendIronclad", enchant=["Swift"]), dict(kind="DefendIronclad", enchant=None)]
        self.assertEqual(resolve("PandorasBox", dict(deck=deck)), dict(transform=2))
        self.assertEqual(resolve("PaelsClaw", dict(deck=deck)), dict(enchant=1))
        self.assertEqual(resolve("NutritiousSoup", dict(deck=deck)), dict(enchant=0))
        self.assertEqual(resolve("PaelsClaw", dict(deck=[dict(kind="UltimateDefend", enchant=None)])),
                         dict(enchant=1))
        self.assertNotIn("get_card", resolve("NeowsBones", self.state))
        self.assertNotIn("get_potion", resolve("PhialHolster", self.state))

    def test_unselected(self):
        actions = list(self.state["actions"])
        actions[-1] = dict(actions[-1], relic_kind="Anchor")
        bad = dict(self.state, actions=actions)
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "unmapped ancient"):
                AncientEncoder(guard=InputGuard(tmp)).encode(bad)
            live = AncientEncoder(guard=InputGuard(tmp, live=True))
            for _ in range(2):
                live.encode(bad)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 2)

    def test_worker(self):
        seeds = ["NEOWQ2229", "NEOWQ5"]
        with ParallelCurriculumPool(1, 2, max_steps=5, f6=True, v6=True,
                                    strict_run=(self.engine, self.out)) as pool:
            runs, _ = pool.collect(seeds, dict.fromkeys(seeds, MULTI_HEAD), net(self.enc),
                                   torch.device("cpu"), packed=True, greedy=True)
        first = next(r for r in runs if r.seed == seeds[0]).observations[0]["action"]
        np.testing.assert_array_equal(first.ids, self.enc.encode(self.state)["action"].ids)

    def test_migration(self):
        dev = torch.device("cpu")
        old = encoder()
        a, b = net(old), net(self.enc)
        opt, adam = torch.optim.AdamW(a.parameters()), torch.optim.AdamW(b.parameters())
        for p in a.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        path = self.out / "fork.pt"
        checkpoint.save(path, a, opt, dev, next_seed=10, updates=1,
                        settings=dict(arm="F8", input_version=5, visible_schema=schema(False)))
        with self.assertRaises(ValueError):
            checkpoint.load(path, b, adam, dev)
        self.assertEqual(checkpoint.load(path, b, adam, dev, from_v5=True)[:2], (10, 1))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
            for key in opt.state[p]:
                self.assertTrue(torch.equal(opt.state[p][key], adam.state[q][key]))
        for state in (self.map_state, self.battle, self.state):
            x = collate([old.encode(state)], dev)
            y = collate([self.enc.encode(state)], dev)
            # Same input must always match. For ancient choices only, the new
            # observation itself deliberately changes the predictions.
            p, v = a(x)
            q, w = b(x if state is self.state else y)
            torch.testing.assert_close(p.probs, q.probs, rtol=0, atol=0)
            torch.testing.assert_close(v, w, rtol=0, atol=0)
        adam.zero_grad()
        q, w = b(y)
        (-q.logits[:, 0].mean() + w.mean()).backward()
        adam.step()
        checkpoint.save(path, b, adam, dev, next_seed=11, updates=2,
                        settings=dict(arm="F8", input_version=6, visible_schema=schema()))
        c = net(self.enc)
        opt2 = torch.optim.AdamW(c.parameters())
        self.assertEqual(checkpoint.load(path, c, opt2, dev)[:2], (11, 2))
        for m, o in ((b, adam), (c, opt2)):
            o.zero_grad()
            q, w = m(y)
            (-q.logits[:, 0].mean() + w.mean()).backward()
            o.step()
        for p, q in zip(b.parameters(), c.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
