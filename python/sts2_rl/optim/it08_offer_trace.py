"""Iteration 8: how often key cards are offered (card rewards, shops) in It-07 runs and whether the macro takes them (400 S8DEV runs)."""
import collections, json
from concurrent.futures import ThreadPoolExecutor
from combat import Combat
from sts2_rl.protocol import ROOT
from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy
from sts2_rl.stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
import sys
WATCH=None  # None = every card
def w(chunk):
    cp=Stage2OnnxCombatPolicy(package_dir=ROOT/'experiments/stage7g_combat_package',conserve_potions=True)
    mp=Cycle5OnnxMacroPolicy(ROOT/'experiments/stage7g_macro_package'); ev=[]; ex=None
    with Combat() as eng:
        for s in chunk:
            st=eng.run_reset(s); mp.reset_episode()
            for _ in range(3000):
                ph=st['phase']
                if ph in ('victory','game_over','stopped'): break
                if ph=='combat':
                    c=st['combat']
                    if not c.get('actions'): break
                    st=eng.run_step(cp.act(c)); continue
                acts=st.get('actions') or []
                if not acts: break
                i=mp.act(st)
                for j,a in enumerate(acts):
                    k=(a.get('card') or {}).get('kind') if a.get('type') in ('pick_card','buy_card') else None
                    if k and (WATCH is None or k in WATCH):
                        ev.append(dict(floor=int(st['total_floor']),price=a.get('price'),gold=st.get('gold'),seed=s,act=int(st['act_index']),phase=ph,type=a.get('type'),kind=k,taken=(j==i),chosen=(acts[i].get('type'),acts[i].get('kind')),n_opts=len(acts),deck=len(st.get('deck',[]))))
                        if ex is None and k=='DemonForm': ex=[{kk:vv for kk,vv in x.items() if kk in('type','kind','price','upgraded')} for x in acts]
                st=eng.run_step(i)
    return ev,ex
N=int(sys.argv[1]) if len(sys.argv)>1 else 400
seeds=[f'S8DEV{i}' for i in range(N)]; ev=[]; exs=[]
with ThreadPoolExecutor(14) as p:
    for e,x in p.map(w,[seeds[k::14] for k in range(14)]): ev+=e; exs.append(x)
json.dump(ev,open(ROOT/f'experiments/it08_diag/offer_trace_it07_all_{N}.json','w'))
# one row per (run, floor, card offer): taken if picked at any decision on that screen
scr=collections.defaultdict(bool)
for e in ev: scr[(e['seed'],e['floor'],e['type'],e['kind'])] |= e['taken']
c=collections.Counter((k[3],k[2],v) for k,v in scr.items())
for k,v in sorted(c.items()): print(k,v)

