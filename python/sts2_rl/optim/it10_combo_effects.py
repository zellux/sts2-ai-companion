"""Iteration 10: single-item values at Act 2 / Act 3 Bosses from the combo data (start fixed effects).

Linear probability model of per-variant win rate on the edit (cards added by kind x upgraded, relics added,
basic / non-basic cards removed, smiths, relics removed), demeaned within each real start, with cluster-robust
(by start) standard errors. Every card / relic is added ~2,000 times per act, so effects are ~±2% precise.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_combo_effects
"""
import json
import numpy as np
import scipy.sparse as sp

from pathlib import Path
from .it10_combo_model import load
D=load(Path('experiments/it10_data/combo_act23'))
rows=D['rows']; starts=D['starts']; bosses=D['bosses']
out={}
for grp,bs in [('act3',('TEST_SUBJECT_BOSS','QUEEN_BOSS','AEONGLASS_BOSS')),('act2',('KAISER_CRAB_BOSS','THE_INSATIABLE_BOSS','KNOWLEDGE_DEMON_BOSS'))]:
    sel=[r for r in rows if starts[r['sid']]['encounter'] in bs]
    names={}; I=[];J=[];V=[]; y=[]; w=[]; sid=[]
    def col(n): return names.setdefault(n,len(names))
    for i,r in enumerate(sel):
        e=r['e']; c=starts[r['sid']]
        for kd,u in e['add']: I.append(i); J.append(col(f'+card:{kd}{"+" if u else ""}')); V.append(1)
        for x in e['radd']: I.append(i); J.append(col(f'+relic:{x}')); V.append(1)
        for j in e['rm']: d=c['deck'][j]; I.append(i); J.append(col('-basic' if d['kind'] in ('StrikeIronclad','DefendIronclad') else '-nonbasic')); V.append(1)
        I.append(i); J.append(col('smith')); V.append(len(e['smith']))
        for j in e['rrm']: I.append(i); J.append(col('-relic')); V.append(1)
        y.append(np.mean(r['wins'])); w.append(len(r['wins'])); sid.append(r['sid'])
    X=sp.csr_matrix((V,(I,J)),shape=(len(sel),len(names))).toarray().astype(np.float64)
    y=np.array(y); sid=np.array(sid)
    # start fixed effects: demean within start
    u,inv=np.unique(sid,return_inverse=True); cnt=np.bincount(inv)
    S=np.zeros((len(u),X.shape[1])); np.add.at(S,inv,X); Xd=X-S[inv]/cnt[inv,None]
    sy=np.bincount(inv,y); yd=y-sy[inv]/cnt[inv]
    beta,*_=np.linalg.lstsq(Xd,yd,rcond=None)
    res=yd-Xd@beta
    # cluster-robust SE by start
    XtX_inv=np.linalg.pinv(Xd.T@Xd)
    G=np.zeros((len(u),X.shape[1])); np.add.at(G,inv,Xd*res[:,None])
    V_=XtX_inv@(G.T@G)@XtX_inv; se=np.sqrt(np.diag(V_))
    inv_names={v:k for k,v in names.items()}
    n_used=(X>0).sum(0)
    tab=[(inv_names[j],float(beta[j]),float(se[j]),int(n_used[j])) for j in range(len(names))]
    tab.sort(key=lambda t:-t[1])
    base=np.mean([np.mean(r['wins']) for r in sel if r['v']==0])
    out[grp]={'base_win':float(base),'n_variants':len(sel),'effects':tab}
    print(grp,'base',round(base,3),'variants',len(sel))
    sig=[t for t in tab if t[1]-1.96*t[2]>0]
    print(' sig+ (%d):'%len(sig),[(t[0],round(100*t[1],1),round(196*t[2],1)) for t in sig[:25]])
    print(' structural:',[(t[0],round(100*t[1],2),round(196*t[2],2)) for t in tab if not t[0].startswith('+')])
    neg=[t for t in tab if t[1]+1.96*t[2]<0]; print(' sig- (%d):'%len(neg),[(t[0],round(100*t[1],1)) for t in neg[-10:]])
json.dump(out,open('experiments/it10_diag/combo_item_effects.json','w'),indent=1)
