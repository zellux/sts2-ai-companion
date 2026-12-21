import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import mechanics_benchmark as bench
from .env import legal_actions
from .model import RunTransformer
from .observation import RunEncoder


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = bench.panel()

    def test_pairs(self):
        self.assertEqual(len(self.cases), 284)
        for case in self.cases:
            for d in (case.a, case.b):
                actions = legal_actions(d.state)
                self.assertTrue(all(0 <= i < len(actions) for i in d.targets))
                if case.metric == "flip":
                    self.assertIn(actions[d.targets[0]]["preview"]["damage"], (6, 9))
                    self.assertEqual(actions[1-d.targets[0]]["preview"]["block"], 5)
                if case.group == "draft":
                    self.assertEqual(actions[-1]["type"], "skip_reward")
                    self.assertEqual(actions[d.targets[0]]["card"]["kind"], case.name.split("_")[1])
            if case.group == "draft":
                self.assertEqual(legal_actions(case.a.state), legal_actions(case.b.state))
            if case.metric == "sequence":
                for step, kind in zip((case.a, case.b), case.name.split("_"), strict=True):
                    act = legal_actions(step.state)[step.targets[0]]
                    self.assertEqual(step.state["combat"]["hand"][act["slot"]]["kind"], kind)

    def test_visibility(self):
        case = next(c for c in self.cases if c.name == "kusarigama_single_bonus")
        for f6 in (False, True):
            enc = RunEncoder(f6=f6)
            a, b = enc.encode(case.a.state), enc.encode(case.b.state)
            changed = [k for k in a if not np.array_equal(a[k].features, b[k].features)]
            self.assertEqual(changed, ["relic"] if f6 else [])
            for k in a:
                for x, y in zip(a[k].ids, b[k].ids, strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_end_is_not_defend(self):
        case = next(c for c in self.cases if c.metric == "flip" and c.a.targets == (0,))
        row = bench.score(case, [0.1, 0.2, 0.7], [0.8, 0.1, 0.1])
        self.assertEqual(row["greedy_flip"], 0)
        self.assertEqual(row["accuracy"], 0.5)
        self.assertEqual(row["correct_mass"], 0.5)
        case = next(c for c in self.cases if c.metric == "sequence")
        self.assertAlmostEqual(bench.score(case, [0.4, 0.4, 0.2], [0.7, 0.3])["p_complete"], 0.28)

    def test_unversioned_f6_checkpoint_layouts(self):
        with tempfile.TemporaryDirectory() as root, torch.random.fork_rng():
            path = Path(root) / "legacy.pt"
            for inputs_v2 in (False, True):
                encoder = RunEncoder(f6=True, inputs_v2=inputs_v2)
                model = RunTransformer(encoder, num_value_heads=5)
                torch.save(dict(format_version=1, model=model.state_dict()), path)
                stage = bench.snapshot(path, self.cases)
                self.assertTrue(stage["relic_display"])
                self.assertEqual(sum(r["n"] for r in stage["results"].values()), len(self.cases))

    def test_checkpoint_layouts(self):
        with tempfile.TemporaryDirectory() as root, torch.random.fork_rng():
            path = Path(root) / "test.pt"
            for f6, heads, version in ((False, 1, 1), (False, 5, 1), (True, 5, 2), (True, 5, 3)):
                model = RunTransformer(RunEncoder(f6=f6, event_offers=version == 3), num_value_heads=heads)
                torch.save(dict(format_version=1, input_version=version, model=model.state_dict()), path)
                stage = bench.snapshot(path, self.cases)
                self.assertEqual(stage["relic_display"], f6)
                self.assertEqual(stage["value_heads"], heads)
                results = stage["results"]
                self.assertEqual(sum(r["n"] for r in results.values()), len(self.cases))
                self.assertIn("draft.Inflame_TwinStrike", results)
                self.assertIn("synergy.Inflame_TwinStrike", results)
                if not f6:
                    self.assertAlmostEqual(results["relic.kusarigama_single_bonus"]["delta"], 0, places=6)


class RelicPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = bench.panel(2)

    def test_engine_triggers(self):
        with bench.Combat() as engine:
            s = engine.reset(1, "CEREMONIAL_BEAST_BOSS", deck=[bench.STRIKE]*10,
                             relics=["PenNib"], max_energy=5)
            for i in range(10):
                if i == 5:
                    s = engine.step(0)  # End the first turn.
                self.assertEqual(s["actions"][0]["preview"]["damage"], 12 if i == 9 else 6)
                before = s["enemies"][0]["hp"]
                s = engine.step(0)
                self.assertEqual(before - s["enemies"][0]["hp"], 12 if i == 9 else 6)

            engine.reset(1, "NIBBITS_WEAK", deck=[bench.STRIKE]*3, relics=["OrnamentalFan"])
            for block in (0, 0, 4):
                self.assertEqual(engine.step(0)["player"]["block"], block)

            s = engine.reset(1, "FLYCONID_NORMAL", deck=[bench.DEFEND]*3, relics=["LetterOpener"])
            hp = [e["hp"] for e in s["enemies"]]
            self.assertGreater(len(hp), 1)
            for damage in (0, 0, 5):
                self.assertEqual([e["hp"] for e in engine.step(0)["enemies"]], [h-damage for h in hp])

    def test_oracles_and_controls(self):
        self.assertEqual(len(self.cases), 572)
        self.assertEqual(self.cases[:284], bench.panel())
        for case in self.cases[284:]:
            if case.metric not in ("switch", "control"):
                continue
            def choose(target):
                return [int(a["type"] == "play" and (i in case.a.targets) == target)
                        for i, a in enumerate(legal_actions(case.a.state))]
            other, target = choose(False), choose(True)
            end = [0] * (len(other)-1) + [1]
            expected = target if case.metric == "switch" else other
            self.assertEqual(bench.score(case, other, expected)["paired_pass"], 1)
            self.assertEqual(bench.score(case, end, expected)["paired_pass"], 0)
            if case.metric == "control":
                self.assertEqual(bench.score(case, other, target)["false_positive"], 1)

    def test_counter_visibility_and_summaries(self):
        for f6 in (False, True):
            encoder = RunEncoder(f6=f6)
            with torch.random.fork_rng():
                model = RunTransformer(encoder, width=32, layers=1).eval()
                results = bench.evaluate(model, encoder, self.cases[284:])
            self.assertEqual(sum(r["n"] for r in results.values()), 288)
            for r in results.values():
                self.assertTrue(0 <= r["order_agreement"] <= 1)
                if "curve" in r:
                    self.assertEqual(sum(c["n"] for c in r["curve"]), r["n"])
            for case in self.cases[284:]:
                if case.name not in ("PenNib_display_only", "LetterOpener_double", "OrnamentalFan_survive"):
                    continue
                a, b = (encoder.encode(d.state) for d in (case.a, case.b))
                self.assertEqual([k for k in a if not np.array_equal(a[k].features, b[k].features)],
                                 ["relic"] if f6 else [])
                if not f6:
                    self.assertAlmostEqual(results["threshold." + case.name]["delta"], 0, places=6)


class AkabekoAuditTests(unittest.TestCase):
    def test_order_and_lethal_grid(self):
        from .akabeko_audit import audit_panel
        cases = audit_panel()
        self.assertEqual(len(cases), 144)
        for lethal, order in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(lethal.name, order.name)
            setup, hit = order.name.split("_")
            self.assertEqual(order.a.state["relics"][-1]["kind"], "OldCoin")
            self.assertEqual(order.b.state["relics"][-1]["kind"], "Akabeko")
            for d, expected in ((order.a, hit), (order.b, hit), (lethal.a, hit), (lethal.b, setup)):
                action = legal_actions(d.state)[d.targets[0]]
                self.assertEqual(d.state["combat"]["hand"][action["slot"]]["kind"], expected)
            self.assertGreater(lethal.b.state["combat"]["enemies"][0]["hp"], 0)
        for i in range(0, len(cases), 4):
            self.assertNotEqual(cases[i].a.targets, cases[i+2].a.targets)
