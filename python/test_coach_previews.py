"""Compare the live wire adapter against a real simulator decision."""
from copy import deepcopy
import unittest

import numpy as np

from coach_decision import combat_child
from coach_f5 import LiveAdapter
from combat import Combat
from sts2_rl.terminal_10m.observation import RunEncoder, collate
from sts2_rl.terminal_10m.test_env import run_state
import torch


class PreviewTests(unittest.TestCase):
    def test_bash_then_strike(self):
        with Combat() as bridge:
            combat = bridge.reset(0, encounter=16, no_relic=True,
                                  deck=["Bash", "StrikeIronclad", "DefendIronclad"])
            index = next(i for i, a in enumerate(combat["actions"])
                         if a.get("target") == 2 and combat["hand"][a["slot"]]["kind"] == "Bash")
            combat = bridge.step(index)
        run = run_state("combat")
        expected = dict(run, combat=combat)
        wire = dict(deepcopy(combat), run=run)
        for card in wire["hand"]:
            card.pop("preview")
            card["preview_vars"] = {"Block": 5} if card["kind"] == "DefendIronclad" else {"Damage": 6}
            if card["target_type"] == "Myself":
                card["target_type"] = "Self"
        for a in wire["actions"]:
            if a["type"] == "play":
                a.pop("preview")
                a["preview_vars"] = ({"Damage": 9} if a["target"] == 2
                                     else wire["hand"][a["slot"]]["preview_vars"])
        before = deepcopy(wire)
        actual, indices = LiveAdapter().prepare(wire)
        self.assertEqual(wire, before)
        self.assertEqual(indices, list(range(len(combat["actions"]))))
        actions = actual["combat"]["actions"]
        self.assertEqual([a["preview"]["damage"] for a in actions if a.get("target")], [6, 9, 6])
        hit = next(a for a in actions if a.get("target") == 2)
        self.assertEqual(combat_child(actual, hit)["combat"]["enemies"][1]["hp"], 11)
        encoder = RunEncoder(f6=True)
        train, live = [collate([encoder.encode(s)], torch.device("cpu")) for s in (expected, actual)]
        for key in train:
            np.testing.assert_array_equal(train[key].features, live[key].features)
            np.testing.assert_array_equal(train[key].mask, live[key].mask)
            for left, right in zip(train[key].ids, live[key].ids, strict=True):
                np.testing.assert_array_equal(left, right)
        del hit["preview"]
        with self.assertRaisesRegex(ValueError, "engine preview"):
            encoder.encode(actual)

    def test_visible_hit_rules(self):
        rows = [dict(kind=k, vars=v, vulnerable_target=True) for k, v in [
            ("TwinStrike", {"Damage": 5}), ("Dismantle", {"Damage": 8}),
            ("FiendFire", {"Damage": 7}), ("PactsEnd", {"Cards": 3, "Damage": 20}),
            ("Spite", {"CalculatedDamage": 5, "Repeat": 3})]]
        with Combat() as bridge:
            previews = bridge._request(op="live_previews", rows=rows, hand_size=5,
                                       exhaust_count=2, lost_hp_this_turn=False)["previews"]
        self.assertEqual([p["repeat"] for p in previews], [2, 2, 4, 1, 1])
        self.assertEqual([p["damage"] for p in previews], [5, 8, 7, 0, 5])
