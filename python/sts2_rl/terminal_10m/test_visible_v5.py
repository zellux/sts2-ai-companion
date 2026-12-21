"""V5 regression tests, including v4 warm start with nonempty AdamW state."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import checkpoint, visible_v5
from .model import RunTransformer
from .observation import RunEncoder, collate
from .identities import visible_ids
from .test_visible_v4 import states


def inputs():
    battle, reward = states()
    c = battle["combat"]
    c.update(turn_plays=[],turn_exhaust=0,turn_discard=0,live_gold=99,pile_modifiers=[[],[],[]])
    for unit in [c["player"],*c["enemies"]]:
        unit["public_counters"] = []
    reward.update(public_map=[],removals=0)
    return battle, reward


def encoder():
    return RunEncoder(f6=True,event_offers=True,v5=True)


def net(enc):
    return RunTransformer(enc,width=32,layers=1,heads=4,num_value_heads=5,value_logits=True).eval()


class TestV5(unittest.TestCase):
    def test_batch_padding(self):
        a,b=inputs()
        z=deepcopy(a)
        c=z["combat"]
        c["draw_pile"]=sorted(c["draw_pile"]*5)
        c["draw_count"]*=5
        c["pile_details"][0]=sorted(c["pile_details"][0]*5)
        enc=encoder()
        m=net(enc)
        x,y,w=[enc.encode(s) for s in (a,b,z)]
        p,v=m(collate([x],"cpu"))
        q,u=m(collate([x,y,w],"cpu"))
        torch.testing.assert_close(p.probs[0],q.probs[0],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(v[0],u[0],atol=1e-6,rtol=1e-5)

    def test_candidates(self):
        a,b=inputs()
        e=encoder()
        def different(s,t,key):
            self.assertFalse(np.array_equal(e.encode(s)[key].features,e.encode(t)[key].features))
        d=deepcopy(a)
        d["combat"]["hand"][0]["replays"]=1
        for k in ("hand","action"):
            different(a,d,k)
        d=deepcopy(a)
        d["combat"]["player"]["public_counters"]=[["Panache",10,1]]
        different(a,d,"combat")
        b["actions"]=[dict(type="skip_reward",reward_kind="potion",reward_index=0,kind="BlockPotion")]
        d=deepcopy(b)
        d["actions"][0]["kind"]="FirePotion"
        different(b,d,"action")
        b["phase"]="card_select"
        b["actions"]=[dict(type="confirm_select")]
        b["selection"]=dict(prompt="Shared(Upgrade)",min=1,max=1,detail=None,picked=[])
        d=deepcopy(b)
        d["selection"]["prompt"]="Shared(Remove)"
        different(b,d,"run")

    def test_top(self):
        a=(("Bludgeon",0),("Bloodletting",0))
        z=[("DefendIronclad",0)]
        c=dict(pile_details=[list(a)+z],_known=a,draw_count=3,cards_drawn_this_combat=0,
               decision=dict(prompt_source="Card:SecretTechnique"))
        d=dict(c,pile_details=[a])
        act=dict(type="choose_pick")
        card=dict(kind="DefendIronclad",upgraded=0)
        self.assertEqual(visible_v5.known(c,d,act,card),a)
        d.update(draws_since_shuffle=1,pile_modifiers=[[],[],[]])
        self.assertFalse(visible_v5.known(c,d,act,card))
        state=dict(combat=dict(hand=[],actions=[dict(type="choose_pick",card=dict(id=i)) for i in (7,1)]))
        self.assertEqual(visible_ids(state,public_only=True)[2].tolist(),[0,0])

    def test_public_stack_after_tutor(self):
        from combat import Combat
        e=encoder()
        deck=["Bloodletting","Bludgeon","Headbutt","Headbutt","Havoc+",
              "SecretTechnique","Rage","DefendIronclad"]
        stacks=[]
        with Combat() as engine:
            for first, second in [("Bloodletting","Bludgeon"),("Bludgeon","Bloodletting")]:
                start=engine.reset(7,encounter=6,hp=6,deck=deck,
                                   relics=["BagOfPreparation"],potions=["BlockPotion"])
                s=dict(inputs()[0],combat=start,relic_display=[[None,"Normal",False]])
                for name in ("Bloodletting","Bludgeon","Headbutt",first,"Headbutt",
                             second,"SecretTechnique","DefendIronclad","Rage","potion"):
                    c=s["combat"]
                    def matches(a):
                        if name=="potion":
                            return a["type"]=="potion"
                        if c["status"]=="decision":
                            return a.get("card",{}).get("kind")==name
                        return a["type"]=="play" and c["hand"][a["slot"]]["kind"]==name
                    i=next(i for i,a in enumerate(c["actions"]) if matches(a))
                    t=dict(s,combat=engine.step(i))
                    e.advance(s,t,i)
                    s=t
                self.assertEqual(s["combat"]["_known"],((second,0),(first,0)))
                stacks.append(e.encode(s)["combat"].ids[0][0])
        self.assertNotEqual(*stacks)

    def test_resume(self):
        torch.manual_seed(1)
        e,f=RunEncoder(f6=True,event_offers=True,v4=True),encoder()
        dev=torch.device("cpu")
        a,b=net(e),net(f)
        opt,adam=torch.optim.AdamW(a.parameters()),torch.optim.AdamW(b.parameters())
        for p in a.parameters():
            p.grad=torch.randn_like(p)
        opt.step()
        state=inputs()[0]
        x,y=[collate([enc.encode(state)],dev) for enc in (e,f)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"check.pt"
            checkpoint.save(path,a,opt,dev,next_seed=10,updates=1,settings=dict(arm="F8",input_version=4))
            self.assertEqual(checkpoint.load(path,b,adam,dev,from_v4=True)[:2],(10,1))
            p,v=a(x)
            q,w=b(y)
            torch.testing.assert_close(p.probs,q.probs)
            torch.testing.assert_close(v,w)
            for k,n in visible_v5.EXTRA.items():
                u,r=a.projections[k].weight,b.projections[k].weight
                pos=e.groups[k][0]
                for left,right in [(u,r)]+[(opt.state[u][h],adam.state[r][h]) for h in ("exp_avg","exp_avg_sq")]:
                    self.assertFalse(right[:,pos:pos+n].any())
                    self.assertTrue(torch.equal(torch.cat((right[:,:pos],right[:,pos+n:]),1),left))
            (-q.logits[:,0].mean()+w.mean()).backward()
            adam.step()
            checkpoint.save(path,b,adam,dev,next_seed=11,updates=2,settings=dict(arm="F8",input_version=5))
            c=net(f)
            opt2=torch.optim.AdamW(c.parameters())
            self.assertEqual(checkpoint.load(path,c,opt2,dev)[:2],(11,2))
            for m,o in [(b,adam),(c,opt2)]:
                o.zero_grad()
                q,w=m(y)
                (-q.logits[:,0].mean()+w.mean()).backward()
                o.step()
            for p,t in zip(b.parameters(),c.parameters(),strict=True):
                self.assertTrue(torch.equal(p,t))
