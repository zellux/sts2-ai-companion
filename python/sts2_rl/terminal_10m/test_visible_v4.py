from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from combat import Combat

from . import checkpoint
from .curriculum import MULTI_HEAD
from .model import RunTransformer
from .observation import RunEncoder, collate
from .rollout_pool import ParallelCurriculumPool
from .test_p0 import examples
from .visible_v4 import WIDTHS, known_cards


def states():
    battle, reward = examples()
    for s in (battle, reward):
        s["relic_display"] = []
    c = battle["combat"]
    c["relics"] = []
    c.update(plays_this_turn=2, lost_hp_this_turn=True, hp_loss_hits_this_combat=2,
             cards_drawn_this_combat=5, discard_pile=[], exhaust_pile=[])
    c["enemies"][0].update(monster_id="AEONGLASS")
    c["actions"][0]["preview"] = {"block": 5}
    c["hand"][0]["upgraded"] = 0
    c["pile_details"] = [[[k, 1, 1, False, 0, False, False, 0, 0] for k in c["draw_pile"]], [], []]
    return battle, reward


def encoder():
    return RunEncoder(f6=True, event_offers=True, v4=True)


class VisibleTests(unittest.TestCase):
    def test_counters(self):
        s, m = states()
        enc = encoder()
        b = enc.encode(s)
        np.testing.assert_allclose(b["enemy"].features[0, -7:-5], [2/6, .75])
        np.testing.assert_allclose(b["combat"].features[0, -42:-38], [.2, 1, .2, .1])
        self.assertEqual(b["action"].features[0, -6], 1)
        self.assertEqual(b["hand"].features[0, -1], 1)
        self.assertEqual(enc.encode(m)["action"].features[0, -5], 1)
        bad = deepcopy(s)
        bad["combat"]["pile_details"][0].reverse()
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            enc.encode(bad)
        del s["combat"]["enemies"][0]["wither_cards_left"]
        with self.assertRaises(KeyError):
            enc.encode(s)

    def test_lethal(self):
        enc = encoder()
        s, _ = states()
        c = s["combat"]
        c["actions"][0].update(target=1, preview={"damage": 10})
        for i, power in enumerate(("Enrage", "PainfulStabs", "Nemesis")):
            powers = [[power, 1]] + ([["Adaptable", 1]] if i < 2 else [])
            c["enemies"][0].update(monster_id="TEST_SUBJECT", hp=5, max_hp=100*(1+i), powers=powers)
            obs = enc.encode(s)
            self.assertEqual(obs["enemy"].features[0, -4+i], 1)
            self.assertEqual(obs["action"].features[0, 24], 1)
            self.assertEqual(obs["action"].features[0, -4], i < 2)
            self.assertEqual(obs["action"].features[0, -2], i == 2)

    def test_real_headbutt(self):
        enc = encoder()
        with Combat() as engine:
            for seed in range(100):
                c = engine.reset(seed, deck=["Headbutt", "PommelStrike", "DefendIronclad"] + ["StrikeIronclad"]*4,
                                 no_relic=True)
                if {"Headbutt", "PommelStrike", "DefendIronclad"} <= {r["kind"] for r in c["hand"]}:
                    break
            s = dict(states()[0], combat=c)
            for name in ("DefendIronclad", "Headbutt", "PommelStrike"):
                c = s["combat"]
                i = next(i for i,a in enumerate(c["actions"]) if a["type"]=="play" and
                         c["hand"][a["slot"]]["kind"] == name)
                t = dict(s, combat=engine.step(i))
                enc.advance(s,t,i)
                if name == "Headbutt":
                    self.assertEqual(t["combat"]["_known"], (("DefendIronclad",0),))
                    ids = enc.encode(t)["combat"].ids
                    self.assertEqual(ids[0][0], enc.combat.protocol.card_to_idx["DefendIronclad"])
                    self.assertEqual(ids[3][0], enc.combat.protocol.card_to_idx["Headbutt"])
                s = t
            self.assertFalse(t["combat"]["_known"])
            self.assertIn("DefendIronclad", [r["kind"] for r in t["combat"]["hand"]])

    def test_choice_and_shuffle(self):
        c = states()[0]["combat"]
        c["decision"] = {"prompt_source": "Card:Headbutt"}
        after = deepcopy(c)
        after["pile_details"][0].append(["Bash",0,2,False,0,False,False,0,0])
        top = known_cards(c, after, {"type":"choose_pick"}, {"kind":"Bash","upgraded":0})
        self.assertEqual(top,(("Bash",0),))
        after["_known"] = top
        self.assertFalse(known_cards(after,c,{"type":"end"},{}))

    def test_migrate_resume(self):
        torch.manual_seed(1)
        src, dst = RunEncoder(f6=True,event_offers=True), encoder()
        device = torch.device("cpu")
        def model(e):
            net = RunTransformer(e,width=32,layers=1,heads=4,num_value_heads=5,value_logits=True)
            return net, torch.optim.AdamW(net.parameters())
        a, opt = model(src)
        x,y = [collate(list(map(e.encode,states())),device) for e in (src,dst)]
        for param in a.parameters():
            param.grad = torch.randn_like(param)
        opt.step()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"t.pt"
            checkpoint.save(path,a,opt,device,next_seed=1,updates=1,settings=dict(arm="F8",input_version=3))
            b, adam = model(dst)
            checkpoint.load(path,b,adam,device,from_v3=True)
            p,v = a(x)
            q,w = b(y)
            torch.testing.assert_close(p.probs,q.probs)
            torch.testing.assert_close(v,w)
            (-q.logits[:,0].mean()+w.mean()).backward()
            for name in (*WIDTHS,"pile"):
                left,right = a.projections[name].weight,b.projections[name].weight
                offset = src.groups[name][0]
                end = offset + right.shape[1] - left.shape[1]
                for k in ("exp_avg","exp_avg_sq"):
                    r = adam.state[right][k]
                    self.assertFalse(r[:,offset:end].any())
                    self.assertTrue(torch.equal(torch.cat([r[:,:offset],r[:,end:]],1),opt.state[left][k]))
                self.assertGreater(right.grad[:,offset:end].norm().item(),0)
            adam.step()
            checkpoint.save(path,b,adam,device,next_seed=2,updates=2,settings=dict(arm="F8",input_version=4))
            d,opt2 = model(dst)
            self.assertEqual(checkpoint.load(path,d,opt2,device)[:2],(2,2))
            for net, optimizer in ((b,adam),(d,opt2)):
                optimizer.zero_grad()
                q,w = net(y)
                (-q.logits[:,0].mean()+w.mean()).backward()
                optimizer.step()
            for left,right in zip(b.parameters(),d.parameters(),strict=True):
                self.assertTrue(torch.equal(left,right))

    def test_parallel(self):
        import combat
        with TemporaryDirectory() as tmp:
            net = RunTransformer(encoder(),width=32,layers=1,heads=4,num_value_heads=5,value_logits=True)
            with ParallelCurriculumPool(1, 8, max_steps=45, f6=True, v4=True,
                                        strict_run=(str(combat.ENGINE),Path(tmp))) as pool:
                seeds = [f"V4PAR{i}" for i in range(8)]
                runs,_ = pool.collect(seeds,dict.fromkeys(seeds,MULTI_HEAD),net,torch.device("cpu"),packed=True)
            self.assertEqual(len(runs),8)
            self.assertTrue(any(o["combat"].ids[3].any() for r in runs for o in r.observations))
