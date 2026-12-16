"""Iteration 8: how Boss fights are lost (Boss HP left, rounds, damage per round) with Combat v5 on S8DEV Boss starts."""
import json, collections, numpy as np
from concurrent.futures import ThreadPoolExecutor
from combat import Combat
from sts2_rl.protocol import ROOT
from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy
cases=[x for x in json.load(open('experiments/it08_combat/harvest_dev.json'))['hard'] if x['room']=='Boss']
def w(chunk):
    pol=Stage2OnnxCombatPolicy(package_dir=ROOT/'experiments/stage7g_combat_package',conserve_potions=True); out=[]
    with Combat() as eng:
        for i in chunk:
            c=cases[i]
            st=eng.reset(seed=500009+7919*i,encounter=c['encounter'],hp=c['hp'],max_hp=c['max_hp'],max_energy=3,deck=c['deck'],relics=c['relics'],potions=c['potions'])
            ehp0=sum(e['max_hp'] for e in st['enemies']); maxseen=ehp0; dealt=0; prev={e['id']:e['hp'] for e in st['enemies']}
            rounds=1
            for _ in range(400):
                if st['status'] not in ('play','decision') or not st.get('actions'): break
                st=eng.step(pol.act(st)); rounds=max(rounds,int(st.get('round',rounds)))
                for e in st.get('enemies',[]):
                    if e['id'] not in prev: maxseen+=e['max_hp']
                    d=prev.get(e['id'],e['hp'])-e['hp']
                    if d>0: dealt+=d
                    prev[e['id']]=e['hp']
            left=sum(max(0,e['hp']) for e in st.get('enemies',[]))
            out.append(dict(enc=c['encounter'],act=c['act'],won=st['status']=='won',rounds=rounds,left_frac=left/max(1,ehp0),dealt_per_round=dealt/rounds,deck=len(c['deck'])))
    return out
idx=list(range(len(cases))); res=[]
with ThreadPoolExecutor(14) as p:
    for o in p.map(w,[idx[k::14] for k in range(14)]): res+=o
json.dump(res,open(ROOT/'experiments/it08_diag/boss_loss_shape_v5.json','w'))
for enc in sorted({r['enc'] for r in res}):
    L=[r for r in res if r['enc']==enc and not r['won']]; W=[r for r in res if r['enc']==enc and r['won']]
    lf=np.array([r['left_frac'] for r in L])
    print(f"{enc:22s} n={len(L)+len(W):3d} win={len(W)/(len(L)+len(W)):.2f} | losses: boss HP left median {np.median(lf):.2f}, <25% left {np.mean(lf<0.25):.2f}, >50% left {np.mean(lf>0.5):.2f}, rounds {np.median([r['rounds'] for r in L]):.0f} | dmg/round lost {np.mean([r['dealt_per_round'] for r in L]):.1f} won {np.mean([r['dealt_per_round'] for r in W]) if W else float('nan'):.1f}")
