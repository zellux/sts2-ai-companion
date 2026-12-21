import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .boss_bench import fingerprint, opening, sha
from .boss_report import collect, table


class BossTests(unittest.TestCase):
    def test_entry(self):
        state = dict(phase="combat", act_index=2, combat={"room": "Boss"}, hp=42)
        self.assertTrue(opening(state))
        self.assertFalse(opening(dict(state, act_index=1)))
        self.assertFalse(opening(dict(state, phase="map")))
        self.assertEqual(fingerprint(state), fingerprint(dict(reversed(list(state.items())))))
        self.assertNotEqual(fingerprint(state), fingerprint(dict(state, hp=41)))

    def test_paired_panel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel = root / "A-0-4.json"
            rows = [dict(seed=f"BOSSTESTV1{i}", hp=40, max_hp=80, potions=0,
                         boss="Queen", entry=str(i)) for i in range(3)]
            rows.append(dict(seed="BOSSTESTV13"))
            panel.write_text(json.dumps(dict(meta=dict(source="A", source_sha="A"),
                                             rows=rows, checked=10)))
            for label, scores in [("A", [[1, 0, 0], [1, 0, 1]]),
                                  ("B", [[0, 1, 0], [1, 1, 0]])]:
                panel.with_suffix(f".{label}.json").write_text(json.dumps(
                    dict(panel=sha(panel), checkpoint=label, wins=scores, checked=[5, 7])))
            args = root, "A", ["A", "B"], 4, 4, 1
            data = collect(*args)
            self.assertEqual(data["models"]["B"]["outcomes"], ["01", "11", "00"])
            text = table(data)
            self.assertIn("1/3 (33.3%) | 66.7% | 2/3 (66.7%) | 1/2 | 25.0", text)
            self.assertIn("B vs A | 1 / 1 |", text)
            self.assertIn("Total | 3 | 1 | 1 | 1 | 0 |", text)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                collect(*args[:-1], 2)
            panel.write_text(panel.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                collect(*args)
