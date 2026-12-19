"""Visible identity features and preservation of F5 previews."""
from copy import deepcopy
import unittest

import numpy as np

from combat import Combat
from .identities import MONSTER_INDEX, STRIKES
from .observation import RunEncoder
from .test_env import run_state


class IdentityTests(unittest.TestCase):
    def test_strikes_and_copies(self):
        with Combat() as bridge:
            self.assertEqual(set(bridge._request(op="strike_kinds")["kinds"]), set(STRIKES))
            c = bridge.reset(3, "SHRINKER_BEETLE_WEAK", no_relic=True,
                             deck=["StrikeIronclad", "StrikeIronclad+", "TwinStrike", "Bash"])
        state = dict(run_state("combat"), combat=c)
        enc = RunEncoder(f6=True)
        obs = enc.encode(state)
        hand, actions = obs["hand"], obs["action"]
        self.assertEqual(obs["enemy"].ids[0][0], MONSTER_INDEX[c["enemies"][0]["monster_id"]])
        self.assertEqual(len(set(hand.ids[-1])), 4)
        strikes = []
        for i, card in enumerate(c["hand"]):
            self.assertEqual(hand.ids[-2][i], card["kind"] != "Bash")
            if card["kind"] == "StrikeIronclad":
                strikes.append((hand.ids[0][i], hand.features[i, 2]))
        self.assertEqual(strikes[0][0], strikes[1][0])
        self.assertNotEqual(strikes[0][1], strikes[1][1])
        for i, action in enumerate(c["actions"]):
            if action["type"] == "play":
                self.assertEqual(actions.ids[-1][i], hand.ids[-1][action["slot"]])
                self.assertGreater(actions.features[i, 13], 0)
        np.testing.assert_array_equal(actions.features, RunEncoder(inputs_v2=True).encode(state)["action"].features)
        nxt = deepcopy(state)
        enc.advance(state, nxt)
        nxt["combat"]["hand"].reverse()
        np.testing.assert_array_equal(enc.encode(nxt)["hand"].ids[-1], hand.ids[-1][::-1])

    def test_slippery_consumes_only_unblocked_hits(self):
        from ..stage2.encoder import slippery_total
        self.assertEqual(slippery_total(7, 2, 0, 2), 2)
        self.assertEqual(slippery_total(7, 3, 0, 2), 9)
        self.assertEqual(slippery_total(7, 3, 8, 1), 8 + 1 + 7)
        self.assertEqual(slippery_total(7, 3, 7, 2), 7 + 2)
        self.assertEqual(slippery_total(7, 3, 22, 2), 21)

    def test_reward_and_relic(self):
        actions = [dict(type="pick_card", card=dict(kind="PommelStrike", card_type="Attack",
                        cost=1, upgraded=u), reward_index=0, card_index=0) for u in (0, 1)]
        state = dict(run_state("rewards", actions), relics=[dict(kind="StrikeDummy")],
                     relic_display=[[0, "Active", False]])
        obs = RunEncoder(f6=True).encode(state)
        np.testing.assert_array_equal(obs["action"].ids[-2], [1, 1])
        self.assertEqual(*obs["action"].ids[0])
        self.assertFalse(np.array_equal(*obs["action"].features))
        np.testing.assert_array_equal(obs["relic"].features, [[1, 0, 1, 0, 0]])
