"""usage: probe.py shard   (16 A10 starts; greedy R145; HP interventions before each Act 3 boss)"""
import sys,json,time,copy
from pathlib import Path
from contextlib import ExitStack
R=Path(__file__).resolve().parents[4];S=R/'target/f11_a10_probe'
sys.path[:0]=[str(R/'python'),str(R/'experiments/terminal_10m/f11_mix')]
import torch
torch.set_num_threads(1)
import evaluate as ev
from sts2_rl.terminal_10m import f7
from sts2_rl.terminal_10m.ascension import append_level
from sts2_rl.terminal_10m.env import legal_actions
ENG=S/'combat-bridge'
shard=int(sys.argv[1]);t0=time.time();K=4
def load(p):
    w=torch.load(R/'target/f11_eval'/p,map_location='cpu',weights_only=True)['model']
    ev.init(ENG,w);return ev.model
ev.ROOT=S
M={'r0':load('0.pt'),'r145':load('policy/145.pt')};enc=ev.encoder
def infer(m,states,level=None):
    obs=[enc.encode(s) for s in states]
    if level is not None:
        for o in obs:
            r=o['run'];f=r.features.copy();f[:,-10:]=0;f[:,-10:-10+level or None]=1
            o['run']=type(r)(f,r.ids)
    pi,v=m(ev.collate(obs,ev.CPU));return pi.logits.argmax(-1).tolist(),v.sigmoid()[:,-1].tolist()
isboss=lambda s:s['phase']=='combat' and s['act_index']==2 and s['combat']['room']=='Boss'
snap=lambda s,v:dict(hp=s['hp'],max_hp=s['max_hp'],pots=len(s['potions']),deck=len(s['deck']),enc=s['combat']['encounter'],boss_id=s['boss_id'],v=v,floor=s['total_floor'])
rows=[dict(seed=shard*16+i,bosses=[],flip={},branches=[]) for i in range(16)]
with torch.inference_mode(),ExitStack() as st:
    envs=[st.enter_context(ev.combat.Combat()) for _ in rows]
    S_={i:e.run_reset(f"F11DIAG{shard*16+i:06}",ascension=10,swap_potions=True) for i,e in enumerate(envs)}
    it=0
    while S_ and it<2500:
        it+=1;ks=list(S_);ss=[S_[k] for k in ks]
        a,v=infer(M['r145'],ss)
        if it%6==0:
            b,vb=infer(M['r145'],ss,9)
            for k,s,x,y,p,q in zip(ks,ss,a,b,v,vb):
                if len(legal_actions(s))>1:
                    f=rows[k]['flip'].setdefault(f"{s['phase']}{s['act_index']+1}",[0,0,0.,0.]);f[0]+=1;f[1]+=x!=y;f[2]+=p;f[3]+=q
        for k,s,x,p in zip(ks,ss,a,v):
            r=rows[k];n=len(r['bosses'])
            if isboss(s) and (n==0 or r['bosses'][-1]['enc']!=s['combat']['encounter']):r['bosses'].append(snap(s,p));n+=1
            if s['phase']=='map' and s['act_index']==2:
                envs[k].run_save(f'm{n}')
                if n==1 and 'second' not in r:r['second']=envs[k]._request(op='run_bosses')
            t=envs[k].run_step(x);enc.advance(s,t,x)
            if t['phase'] in('victory','game_over'):
                r['win']=t['phase']=='victory';r['floor']=t['total_floor'];del S_[k]
            else:S_[k]=t
    main=time.time()-t0
    jobs={k:[(n,arm,j) for n in range(len(r['bosses'])) for arm in ('r145','full','r0') for j in range(K)] for k,r in enumerate(rows)}
    act={}
    def start(k):
        if not jobs[k]:act.pop(k,None);return
        n,arm,j=jobs[k].pop();e=envs[k];s=e.run_load(f'm{n}');assert e.run_reseed(9000+j)
        s=e._request(op='run_set_hp',frac=1.0 if arm=='full' else s['hp']/s['max_hp'])
        act[k]=[s,dict(at=n,arm=arm,j=j,hp0=s['hp'],bosses=[],steps=0)]
    for k in range(16):start(k)
    while act:
        for m,arms in (('r145',('r145','full')),('r0',('r0',))):
            ks=[k for k in act if act[k][1]['arm'] in arms]
            if not ks:continue
            a,v=infer(M[m],[act[k][0] for k in ks])
            for k,x,p in zip(ks,a,v):
                s,b=act[k];b['steps']+=1
                if isboss(s) and (not b['bosses'] or b['bosses'][-1]['enc']!=s['combat']['encounter']):b['bosses'].append(snap(s,p))
                t=envs[k].run_step(x);enc.advance(s,t,x)
                if t['phase'] in('victory','game_over'):
                    b['win']=t['phase']=='victory';rows[k]['branches'].append(b);start(k)
                else:act[k][0]=t
(S/f'p{shard}.json').write_text(json.dumps(rows))
print(shard,'main',round(main),'total',round(time.time()-t0),'wins',sum(r.get('win',0) for r in rows),'b1',sum(len(r['bosses'])>0 for r in rows),'b2',sum(len(r['bosses'])>1 for r in rows))
