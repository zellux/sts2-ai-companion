"""Regression cases for visible offer conditioning and the F6 -> F7 v3 fork."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from coach_event_tags import DOLLS, DYNAMIC, TAGS, visible_tag
from . import checkpoint
from .event_inputs import resolve, ROLES, RULES, SCALES
from .input_guard import InputGuard
from .model import RunTransformer
from .observation import RunEncoder, collate
from .test_env import run_state
from .test_inputs import examples


def option(key, **offer):
    event = key.split(".")[0].title().replace("_", "")
    return dict(type="event_option", event_id=event, index=0, text_key=key,
                tag=visible_tag(key, event), offer=offer)


def trades():
    actions = [option("RELIC_TRADER.pages.INITIAL.options." + slot, give_relic="Anchor", get_relic=kind)
               for slot, kind in (("TOP", "Vajra"), ("MIDDLE", "Akabeko"))]
    actions[1]["index"] = 1
    return dict(run_state("event", actions), relic_display=[], boss_id="THE_KIN_BOSS")


class EventTests(unittest.TestCase):
    def test_contract(self):
        enc = RunEncoder(f6=True, event_offers=True)
        self.assertEqual(set(enc.inputs.events) - {"Neow", "TestActGated", "TestEventCombat"}, set(RULES))
        for key, tag in TAGS.items():
            row = option(key)
            self.assertIn(tag, RULES[row["event_id"]])
            self.assertEqual(row["tag"], tag)
        for rules in RULES.values():
            for fields in rules.values():
                for k, v in fields.items():
                    if k in ROLES and v != "@":
                        self.assertGreater(enc.inputs.role_tables[k][v], 1)
                    else:
                        self.assertTrue(k in ROLES or k in SCALES)

    def test_dynamic_pages(self):
        for key, tag in DYNAMIC.items():
            event = "DollRoom" if key in DOLLS.values() else key.split(".")[0].title().replace("_", "")
            self.assertEqual(visible_tag(key, event), tag)
            self.assertIn(tag, RULES[event])
        for relic, key in DOLLS.items():
            row = dict(event_id="DollRoom", text_key=key, tag="TAKE", offer=dict(get_relic=relic))
            self.assertEqual(resolve(row, {})["get_relic"], relic)
        self.assertEqual(visible_tag("TABLET_OF_TRUTH.pages.DECIPHER_9.options.DECIPHER", "TabletOfTruth"), "")
        key = "WAR_HISTORIAN_REPY.pages.INITIAL.options.UNLOCK_CAGE"
        self.assertEqual(visible_tag(key, "WarHistorianRepy", second=True), "SECOND_UNLOCK_CAGE")

    def test_visible_offers(self):
        enc = RunEncoder(f6=True, event_offers=True)
        def tokens(action):
            return enc.encode(run_state("event", [action]))["action"]
        def value(a, field):
            return tokens(a).features[0, -len(SCALES) + list(SCALES).index(field)] * SCALES[field]
        key = "ABYSSAL_BATHS.pages.ALL.options.LINGER"
        for n in (4, 9):
            action = option(key, Damage=n)
            self.assertAlmostEqual(value(action, "damage"), n, places=5)
            self.assertAlmostEqual(value(action, "max_gain"), 2)
        for gold in (26, 44):
            a = option("WHISPERING_HOLLOW.pages.INITIAL.options.GOLD", Gold=gold)
            self.assertAlmostEqual(value(a, "pay"), gold, places=5)
            self.assertAlmostEqual(value(a, "potions"), 2)
        self.assertEqual(resolve(option("COLOSSAL_FLOWER.pages.REACH_DEEPER_1.options.REACH_DEEPER_2"), {})["damage"], 6)
        self.assertEqual(resolve(option("TABLET_OF_TRUTH.pages.DECIPHER_4.options.DECIPHER",
                                        DecipherMaxHpLoss=37), {})["all_upgrades"], 1)
        self.assertEqual(resolve(option("WELCOME_TO_WONGOS.pages.INITIAL.options.BARGAIN_BIN"), {}),
                         dict(pay=100, relics=1))
        row = enc.encode(trades())["action"]
        self.assertNotEqual(*row.ids[3])
        self.assertEqual(*row.ids[4])
        a = option("THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION", give_potion="FoulPotion", card_type="Skill")
        self.assertEqual(value(a, "skill"), 1)
        self.assertGreater(tokens(a).ids[7][0], 1)

    def test_unselected_and_live_guard(self):
        with TemporaryDirectory() as tmp:
            state = trades()
            state["actions"][1]["offer"].pop("get_relic")
            with self.assertRaisesRegex(ValueError, "get_relic"):
                RunEncoder(f6=True, event_offers=True, guard=InputGuard(tmp)).encode(state)
            live = RunEncoder(f6=True, event_offers=True, guard=InputGuard(tmp, live=True))
            live.encode(state)
            live.encode(state)
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 2)
            state["actions"][1]["offer"]["get_relic"] = "Unregistered"
            with self.assertRaisesRegex(ValueError, "unknown"):
                RunEncoder(f6=True, event_offers=True).encode(state)

    def test_migrate_and_resume(self):
        device = torch.device("cpu")
        old = RunEncoder(f6=True, inputs_v2=False)
        new = RunEncoder(f6=True, event_offers=True)
        states = [trades(), *examples()]
        def setup(enc):
            net = RunTransformer(enc, width=16, layers=1, heads=2, num_value_heads=5, value_logits=True)
            return net, torch.optim.AdamW(net.parameters())
        def step(net, opt, batch):
            opt.zero_grad()
            p, v = net(batch)
            (p.probs[:, 0].sum() + v.sum()).backward()
            opt.step()
        net, opt = setup(old)
        before = collate(list(map(old.encode, states)), device)
        after = collate(list(map(new.encode, states)), device)
        step(net, opt, before)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "parent.pt"
            checkpoint.save(path, net, opt, device, next_seed=8, updates=1, settings={"arm": "F6"})
            model, adam = setup(new)
            checkpoint.load(path, model, adam, device)
            p, v = net(before)
            q, w = model(after)
            torch.testing.assert_close(p.probs, q.probs)
            torch.testing.assert_close(v, w)
            x, y = net.projections["action"].weight, model.projections["action"].weight
            a, b = old.groups["action"][0], new.groups["action"][0]
            for k in ("exp_avg", "exp_avg_sq"):
                src, dst = opt.state[x][k], adam.state[y][k]
                self.assertTrue(torch.equal(src[:, a:], dst[:, b:b + src.shape[1] - a]))
                self.assertFalse(dst[:, a:b].any())
                self.assertFalse(dst[:, b + src.shape[1] - a:].any())
            step(model, adam, after)
            self.assertTrue(y[:, b + x.shape[1] - a:].any())
            checkpoint.save(path, model, adam, device, next_seed=16, updates=1, settings={"arm": "F7", "input_version": 3})
            resumed, opt2 = setup(new)
            self.assertEqual(checkpoint.load(path, resumed, opt2, device)[:2], (16, 1))
            step(model, adam, after)
            step(resumed, opt2, after)
            for left, right in zip(model.parameters(), resumed.parameters(), strict=True):
                self.assertTrue(torch.equal(left, right))
