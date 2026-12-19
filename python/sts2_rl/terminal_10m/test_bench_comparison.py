import unittest

from .bench_comparison_report import MODELS, paired, project_root


class ComparisonTests(unittest.TestCase):
    def test_resample_by_seed(self):
        # Both observations from the same seed must move together.
        values = [[0,1,0,0,0,0],[1,0,0,0,0,0],[0,0,0,0,0,0]]
        diff = paired(values, ["one","one","two"])[MODELS[1]+" vs "+MODELS[0]]
        self.assertEqual(diff, dict(delta=0,ci95=[0,0],higher=1,lower=1))

    def test_world_order_and_free_choice(self):
        ans = dict(moves=[2,0],outcomes=[1,0,1,1])
        score = project_root(dict(panel="E"),dict(move=1,p=[.2,.7,.1]),ans)
        self.assertEqual(score["free_choice_in_pair"],0)
        self.assertEqual(score["act_clear"],.5)
        score = project_root(dict(panel="E"),dict(move=2,p=[.2,.3,.5]),ans)
        self.assertEqual(score["free_choice_in_pair"],1)
        self.assertEqual(score["act_clear"],1)

    def test_critic(self):
        score = project_root(dict(panel="F"),dict(v=.5),dict(rate=.5,outcomes=[1,0],stops=[["victory",48,2],["game_over",30,5]]))
        self.assertAlmostEqual(score["mse"],.002**2)
        self.assertEqual(score["raw_rate_mse"],0)

    def test_unknown_end(self):
        with self.assertRaises(ValueError):
            project_root(dict(panel="D"),dict(end="stopped"),None)
