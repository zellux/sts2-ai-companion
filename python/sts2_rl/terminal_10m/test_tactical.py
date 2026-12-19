import os
import unittest

from .observation import RunEncoder
from .tactical import PAIRS, enemy_phase, fixtures, grade, name, panel


class TacticalTests(unittest.TestCase):
    cases = {x["id"]: x for x in fixtures()}

    def test_population(self):
        self.assertEqual(len(self.cases), 33)
        self.assertEqual([k for k, c in self.cases.items() if not c["accepted"]], ["C08"])
        self.assertEqual(len(PAIRS), 8)
        for a, b in PAIRS:
            self.assertEqual(self.cases[a]["hand"], self.cases[b]["hand"])
            self.assertFalse(any(p in self.cases[b]["accepted"] for p in self.cases[a]["accepted"]))

    def test_counterattack(self):
        enemy = [dict(id=1, hp=6)]
        player = dict(hp=1, block=12, powers=[["FlameBarrier", 4]])
        self.assertEqual(enemy_phase(player, enemy, {1: [6, 3]}), (True, True))
        self.assertEqual(enemy_phase(player, enemy, {1: [18, 1]}), (False, False))
        self.assertEqual(enemy_phase(dict(player, block=11), enemy, {1: [6, 3]}), (False, False))
        weak = dict(player, powers=[["FlameBarrier", 2]])
        self.assertEqual(enemy_phase(weak, enemy, {1: [6, 3]}), (False, False))
        self.assertEqual(enemy_phase(weak, enemy, {1: [6, 2]}), (True, False))
        for key, right, wrong in [("C23", "Strike@A", "Strike@B"), ("C24", "Strike@B", "Strike@A")]:
            case = self.cases[key]
            self.assertIsNone(grade(case, ("FlameBarrier", right))["miss"])
            self.assertIsNone(grade(case, (right, "FlameBarrier"))["miss"])
            self.assertEqual(grade(case, ("FlameBarrier", wrong))["miss"], 2)
            self.assertEqual(grade(case, (wrong, "FlameBarrier"))["miss"], 1)

    def test_paths(self):
        c = self.cases["C05"]
        path, = map(tuple, c["accepted"])
        self.assertEqual(len(path), 7)
        self.assertEqual(grade(c, path[:2])["miss"], 3)
        self.assertEqual(grade(c, path[:2] + ("Headbutt:Wound",))["miss"], 3)
        self.assertEqual(grade(self.cases["C22"], ("Thunderclap", "Strike@A"))["miss"], 2)
        self.assertFalse(grade(self.cases["C25"], ("BurningPact:Defend",))["first"])
        for i in range(1, 7):
            case = self.cases[f"C{27+i}"]
            self.assertEqual(case["prefix"], list(path[:i]))
            self.assertEqual(case["accepted"], [list(path[i:])])
        for case in self.cases.values():
            for p in case["accepted"]:
                self.assertIsNone(grade(case, tuple(p))["miss"])

    @unittest.skipUnless(os.getenv("STS_TACTICAL"), "build with --features tactical")
    def test_engine_and_policy_boundary(self):
        nodes = panel()  # Re-enumerates and verifies every reference solution.
        self.assertEqual(set(nodes), set(self.cases) - {"C08"})
        self.assertEqual(len(self.cases["C18"]["accepted"]), 43)
        for key, node in nodes.items():
            state = node["state"]
            c = state["combat"]
            self.assertFalse({"children", "goal", "accepted", "next"} & c.keys())
            case = self.cases[key]
            if "prefix" not in case:
                self.assertEqual(list(map(name, c["hand"])), case["hand"])
                self.assertEqual(c["discard_pile"], case["discard"])
                self.assertEqual(c["draw_pile"], case["draw"])
                self.assertEqual(c["lost_hp_this_turn"], case["lost_hp_this_turn"])
                self.assertEqual(c["player"]["hp"], case["hp"])
                self.assertEqual(c["energy"], case["energy"])
                self.assertEqual(c["plays_this_turn"], 0)
                self.assertNotIn("BagOfPreparation", c["relics"])
        for key, attacks in [("C23", [[18, 1], [6, 3]]), ("C24", [[6, 3], [18, 1]])]:
            enemies = nodes[key]["state"]["combat"]["enemies"]
            self.assertEqual([e["intents"][0]["attack"] for e in enemies], attacks)
        for f6 in (False, True):
            encoder = RunEncoder(f6=f6)
            # Same total damage, distinct per-hit damage and repeat count.
            a, b = [encoder.encode(nodes[k]["state"])["enemy"].features for k in ("C23", "C24")]
            self.assertEqual(a[:, 7].tolist(), b[:, 7].tolist())
            self.assertNotEqual(a[:, 5:7].tolist(), b[:, 5:7].tolist())
            self.assertEqual(a[:, 5:7].tolist(), b[::-1, 5:7].tolist())
            for key in nodes:
                node = nodes[key]
                obs = encoder.encode(node["state"])
                self.assertEqual(len(obs["action"].features), len(node["labels"]))
        node = nodes["C29"]
        pick = node["next"][str(node["labels"].index("Headbutt"))]
        self.assertCountEqual(pick["labels"], [":Bloodletting", ":Wound"])
        self.assertIs(pick["next"][str(pick["labels"].index(":Bloodletting"))], nodes["C30"])

    @unittest.skipUnless(os.getenv("STS_TACTICAL"), "build with --features tactical")
    def test_search_without_answer_fields(self):
        from .tactical_search import search

        cases = [{k: v for k, v in c.items() if k not in ("goal", "accepted", "damage", "task")}
                 for c in fixtures() if "prefix" not in c]
        nodes = panel(cases, full_tree=True)

        def uniform(state):
            return [1.] * len(state["combat"]["actions"])

        for key, root in nodes.items():
            self.assertEqual(len(root["next"]), len(root["labels"]))
            lines = list(search(root, uniform))
            case = self.cases[key]
            best = max(lines, key=lambda line: line[0])
            if case["goal"] == "unavoidable_loss":
                self.assertFalse(any(len(line[0]) > 1 and line[0][2] for line in lines))
            else:
                self.assertIsNone(grade(case, best[1])["miss"], key)
