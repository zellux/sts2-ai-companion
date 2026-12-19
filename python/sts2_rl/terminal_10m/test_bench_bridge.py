import unittest

from combat import Combat


class CombatSeedTests(unittest.TestCase):
    def test_branch_determinization(self):
        with Combat() as e:
            s = e.run_reset("QB1SMOKE")
            e.run_save()
            e.runs_fork()
            with self.assertRaisesRegex(ValueError, "combat_seed requires"):
                e.runs_step([dict(combat_seed=1)])
            while s["phase"] != "combat":
                s = e.run_step(0)
            e.run_save()
            e.runs_fork(n=3)
            snapshots = e.runs_step([dict(combat_seed=i) for i in (11, 11, 22)])
            for t in snapshots:
                self.assertEqual(t, s)
            end = next(i for i,a in enumerate(s["combat"]["actions"]) if a["type"]=="end")
            a,b,c = e.runs_step([dict(index=end)]*3)
            self.assertEqual(a,b)
            self.assertNotEqual(a["combat"]["hand"],c["combat"]["hand"])
            self.assertEqual(e.run_load(), s)
