import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .mechanics import cases, template
from .mechanics_report import update
from .observation import RunEncoder


class MechanicsTests(unittest.TestCase):
    def test_counter_pairs(self):
        encoder = RunEncoder(f6=True)
        samples = list(cases(template()))
        self.assertEqual(len(samples), 588)
        seen = {}
        for (name, hp, n), state, index in samples:
            obs = encoder.encode(state)
            if name == "shop":
                self.assertEqual(obs["action"].ids[1][index],
                                 encoder.combat.protocol.relic_to_idx["Kusarigama"])
                continue
            c = state["combat"]
            a = c["actions"][index]
            self.assertEqual(a["preview"]["damage"], 6)
            self.assertEqual(a["target"], c["enemies"][0]["id"])
            self.assertEqual(c["enemies"][0]["hp"], hp)
            if name == "combo":
                self.assertEqual([a["preview"]["damage"] for a in c["actions"][:3]], [6, 0, 6])
            np.testing.assert_allclose(obs["relic"].features[-1], [1, n/10, n == 2, 0, 0])
            if n == 0:
                seen[name] = state
            else:
                self.assertEqual(dict(state, relic_display=None), dict(seen[name], relic_display=None))

    @patch("sts2_rl.terminal_10m.mechanics_report.publish")
    @patch("sts2_rl.terminal_10m.mechanics_report.subprocess.run")
    def test_milestones(self, run, publish):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "state.json").write_text(json.dumps({"batches": [{"round": 301}]}))
            (root / "mechanics").mkdir()
            for n in ("000", "200"):
                (root / "mechanics" / (n + ".json")).touch()
            update(root)
            self.assertEqual([Path(call.args[0][-2]).name for call in run.call_args_list],
                             ["tier-100.pt", "tier-300.pt"])
            publish.assert_called_once_with(root)
