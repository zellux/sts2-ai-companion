"""Run under the same isolated interpreter as the experiment."""
import unittest
from collections import Counter
import torch
import trial as t
from forks import compatible, look, policy, WORLDS, DEPTH
from report import paired


class SwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.setup()
        cls.row = t.json.loads((t.OUT/"QB1FULL/batch-0000.json").read_text())[0]

    def test_pairing(self):
        d = paired([0,1,1,0],[1,0,1,1])
        self.assertEqual((d["gained"],d["lost"],d["delta_pp"]),(2,1,25.0))

    def test_route(self):
        self.assertTrue(t.final(dict(phase="combat",act_index=2,combat=dict(room="Boss"))))
        self.assertFalse(t.final(dict(phase="combat",act_index=1,combat=dict(room="Boss"))))
        self.assertFalse(t.final(dict(phase="combat",act_index=2,combat=dict(room="Elite"))))
        self.assertFalse(t.final(dict(phase="rewards")))

    @torch.inference_mode()
    def test_root(self):
        with t.Combat() as e:
            r = self.row
            s = e.run_reset(r["seed"])
            for i in r["actions"][:r["position"]]:
                s = t.advance(e,s,i)
            self.assertEqual(t.digest(s),r["entry"])
            self.assertTrue(t.final(s))
            c = s["combat"]
            self.assertIsNone(compatible(c,Counter()))
            self.assertEqual(compatible(dict(c,potions=c["potions"]*2),Counter()),"capacity")
            x = policy([s],True,Counter())[0]
            self.assertEqual(int(x.argmax()),t.specialist.act(c))
            self.assertEqual(len(x),len(c["actions"]))
            e.run_save("root")
            e.runs_fork("root",3)
            branches = e.runs_step([dict(combat_seed=w) for w in (11,11,22)])
            for snap in branches:
                self.assertEqual(s,snap)
            end = next(i for i,a in enumerate(c["actions"]) if a["type"]=="end")
            a,b,d = e.runs_step([dict(index=end)]*3)
            self.assertEqual(a,b)
            self.assertNotEqual(a["combat"]["hand"],d["combat"]["hand"])
            self.assertEqual(e.run_load("root"),s)
            true_next = e.run_step(end)
            e.run_load("root")
            stats = Counter()
            look(e,s,t.np.ones(len(x))/len(x),0,True,stats,Counter())
            self.assertEqual(stats["branches"],2*WORLDS)
            self.assertTrue(2*WORLDS<=stats["nodes"]<=2*WORLDS*DEPTH)
            self.assertEqual(e.run_step(end),true_next)


if __name__=="__main__":
    unittest.main()
