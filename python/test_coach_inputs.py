import json
import unittest
from collections import Counter

from audit_coach_inputs import conversions, decisions


class TraceChecks(unittest.TestCase):
    def test_existing_copies_only(self):
        before = Counter({("Strike", False): 4, ("Strike", True): 1})
        self.assertEqual(conversions(before, Counter({("Strike", True): 5})), 4)
        self.assertEqual(conversions(before, before + Counter({("Strike", True): 5})), 0)
        self.assertEqual(conversions(before, Counter({("Defend", True): 5})), 0)
        after = Counter({("Strike", False): 3, ("Strike", True): 2})
        self.assertEqual(conversions(before, after), 1)

    def test_never_pair_across_frames(self):
        data = [{"snapshot": {"floor": 1}}, {"inputs": {"old": True}},
                {"snapshot": {"floor": 2}}, {"indices": [0]},
                {"snapshot": {"floor": 3}}, {"phase": "shop", "inputs": {"new": True}},
                {"indices": [3, 1]}, {"indices": [1]}]
        lines = [json.dumps(r) + "\n" for r in data] + ['{"snap']
        self.assertEqual(list(decisions(lines)), [({"floor": 3}, "shop", {"new": True}, [3, 1])])

    def test_deck_upgrade_ratio_in_both_input_versions(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from audit_coach_inputs import RunEncoder, audit
        from sts2_rl.terminal_10m.test_env import run_state

        state = run_state("shop", [{"type": "leave_shop"}])
        state.update(relic_display=[], deck=[
            dict(kind="Bash", upgraded=1, upgradable=False, card_type="Attack"),
            dict(kind="DefendIronclad", upgraded=0, upgradable=True, card_type="Skill")])
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            path = Path(folder) / "trace.jsonl"
            for v2 in (False, True):
                obs = RunEncoder(f6=True, inputs_v2=v2).encode(state)
                values = {k: dict(features=v.features.tolist(), ids=[i.tolist() for i in v.ids])
                          for k, v in obs.items()}
                rows = [dict(snapshot=dict(run=state, actions=state["actions"])),
                        dict(phase="shop", inputs=values), dict(indices=[0])]
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                self.assertFalse(audit([path]))
                values["run"]["features"][0][15] = 1.0
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                self.assertEqual(audit([path]), {"run[15]": 1})
