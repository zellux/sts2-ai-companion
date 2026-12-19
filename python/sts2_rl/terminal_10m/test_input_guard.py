import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .input_guard import InputGuard
from .observation import RunEncoder
from .test_env import run_state


class GuardTests(unittest.TestCase):
    def test_known_and_unknown(self):
        with TemporaryDirectory() as tmp:
            encoder = RunEncoder(f6=True, guard=InputGuard(tmp))
            card = dict(kind="TheBomb", card_type="Skill", cost=2)
            state = dict(run_state("shop", [dict(type="buy_card", card=card)]),
                         boss_id="THE_KIN_BOSS", relic_display=[])
            encoder.encode(state)
            for name in ("FutureCard", "__UNKNOWN__", None):
                card["kind"] = name
                with self.assertRaisesRegex(ValueError, "cards"):
                    encoder.encode(state)
            files = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(files), 3)
            self.assertTrue(all("state" in json.loads(f.read_text()) for f in files))

    def test_live_warns_once(self):
        with TemporaryDirectory() as tmp:
            guard = InputGuard(tmp, live=True)
            state = dict(run_state("map", [dict(type="choose_node", point_type="Unknown")]),
                         boss_id="THE_KIN_BOSS")
            guard(state)
            self.assertFalse(list(Path(tmp).iterdir()))
            state["actions"][0]["point_type"] = "Future"
            guard(state)
            guard(state)
            self.assertEqual(len(list(Path(tmp).iterdir())), 1)
