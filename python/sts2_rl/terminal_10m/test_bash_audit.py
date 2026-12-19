import unittest

import torch

from .bash_audit import panel, summarize
from .mechanics_benchmark import RunEncoder, RunTransformer, evaluate, legal_actions


class BashAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(panel())

    def test_matching_and_actions(self):
        self.assertEqual(len(self.cases), 140)
        by_key = {(c.group, c.name): c for c in self.cases}
        self.assertEqual(len(by_key), 140)
        for c in self.cases:
            foe, seed, hp = c.name.split(":")
            active = c.group == "akabeko"
            if active:
                plain = by_key["plain", c.name]
                for field in ("hand", "enemies", "energy"):
                    a, b = (case.a.state["combat"][field] for case in (plain, c))
                    if field == "hand":
                        a, b = ([h["kind"] for h in hand] for hand in (a, b))
                    self.assertEqual(a, b)
            self.assertEqual(c.a.state["combat"]["relics"],
                             ["BurningBlood"] + (["Akabeko"] if active else []))
            self.assertEqual(c.a.state["combat"]["enemies"][0]["hp"], int(hp))
            self.assertEqual(c.b.state["combat"]["enemies"][0]["hp"], int(hp)-(26 if active else 8))
            self.assertEqual(c.a.targets[0], int((seed == "1") == active))
            for decision, kind in zip((c.a, c.b), (["TwinStrike", "Bash"] if active else
                                                   ["Bash", "TwinStrike"]), strict=True):
                action = legal_actions(decision.state)[decision.targets[0]]
                self.assertEqual(decision.state["combat"]["hand"][action["slot"]]["kind"], kind)

    def test_matched_passes(self):
        rows = {}
        for c in self.cases:
            # Opposite successes with equal marginal rates must yield zero joint passes.
            correct = int((c.group == "plain") == (c.name.split(":")[1] == "1"))
            rows[c.group + "." + c.name] = dict(greedy_a=correct, greedy_b=1, greedy_complete=correct,
                                               p_a=correct, p_b=1, p_complete=correct)
        result = summarize(rows)
        for name, n in (("open", 10), ("matched", 40), ("lethal", 40)):
            self.assertEqual(result[name]["n"], n)
            self.assertEqual(result["original_" + name]["n"], n//5)
            self.assertEqual(result[name]["greedy_complete"],
                             dict(both=0, plain_only=n//2, akabeko_only=n//2, neither=0))

    def test_both_layouts(self):
        for f6 in (False, True):
            enc = RunEncoder(f6=f6)
            with torch.random.fork_rng():
                model = RunTransformer(enc, width=32, layers=1).eval()
                result = summarize(evaluate(model, enc, self.cases))
            for r in result.values():
                self.assertEqual(sum(r["greedy_complete"].values()), r["n"])
