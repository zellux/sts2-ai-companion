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

    def test_fork(self):
        from .f7 import parent_history, validate_parent
        from .curriculum import milestone_weights

        settings = dict(arm="F6", num_value_heads=5, size=512, first_offset=0,
                        learning_rate=5e-6, seed_prefix="F6HUD")
        cfg = dict(settings, arm="F7", first_offset=6144)
        validate_parent(6144, 12, settings, cfg)
        with self.assertRaises(ValueError):
            validate_parent(6143, 12, settings, cfg)
        rows = [dict(round=i, size=512, wins=i, boss_arrivals=[512, 300, 100],
                     boss_passes=[300, 100, i]) for i in range(1, 15)]
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "state.json").write_text(json.dumps(dict(config=settings, batches=rows)))
            history = parent_history(Path(tmp) / "tier-012.pt", 12, settings)
            self.assertEqual(milestone_weights(history), milestone_weights(rows[:12]))
