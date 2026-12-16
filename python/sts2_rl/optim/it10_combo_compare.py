"""Iteration 10: converged additive model vs set (interaction) model, paired per start and per boss.

The additive baseline is a per-boss logistic regression on card / relic counts plus deck-size density and HP
terms, fit full-batch with L-BFGS (the SGD additive in it10_combo_model is under-fit). A gain of the set model
over this baseline is what combinations add beyond single items.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_combo_compare
"""
import json
import numpy as np
import torch

from pathlib import Path
from .it10_combo_model import load, counts, binom_nll, SetModel, predict
torch.set_num_threads(14)
D=load(Path('experiments/it10_data/combo_act23')); X=counts(D)
size=(D['ctok']>0).sum(1).astype(np.float32)[:,None]; hp=D['scal']
nb=len(D['bosses']); tr=~D['dev']; dv=D['dev']
k=torch.from_numpy(D['k']); m=torch.from_numpy(D['m'])
F=np.concatenate([X, X/size, size/30, 30/size, hp, hp**2, hp[:,:1]*size/30],1)
w_=F.shape[1]+1; Fb=np.zeros((len(F),nb*w_),np.float32)
for b in range(nb):
    mb=D['boss']==b; Fb[mb,b*w_:(b+1)*w_-1]=F[mb]; Fb[mb,(b+1)*w_-1]=1
Fb=torch.from_numpy(Fb)
w=torch.zeros(Fb.shape[1],requires_grad=True)
opt=torch.optim.LBFGS([w],lr=1,max_iter=500,history_size=50,line_search_fn='strong_wolfe')
def clo():
    opt.zero_grad(); l=binom_nll(Fb[tr]@w,k[tr],m[tr]).sum()/m[tr].sum()+1e-6*(w*w).sum(); l.backward(); return l
for _ in range(4): opt.step(clo)
pa=torch.sigmoid(Fb[dv]@w).detach().numpy()
sm=SetModel(2*len(D['cards'])+1,len(D['relics'])+1,nb); sm.load_state_dict(torch.load('experiments/it10_data/combo_models_act23/set.pt'))
T=dict(S=torch.from_numpy(D['scal']),B=torch.from_numpy(D['boss']),C=torch.from_numpy(D['ctok']),R=torch.from_numpy(D['rtok']))
ps=torch.sigmoid(predict(sm,T,np.where(dv)[0])).numpy()
kd,md,sd,bd=D['k'][dv],D['m'][dv],D['sid'][dv],D['boss'][dv]
def ll(p): p=np.clip(p,1e-6,1-1e-6); return -(kd*np.log(p)+(md-kd)*np.log(1-p))
rng=np.random.default_rng(0); out={}
for b in list(range(nb))+[None]:
    mb=np.ones(len(kd),bool) if b is None else bd==b
    us,inv=np.unique(sd[mb],return_inverse=True)
    la=np.bincount(inv,ll(pa)[mb]); ls=np.bincount(inv,ll(ps)[mb]); mm=np.bincount(inv,md[mb])
    diff=(la-ls)/mm; boot=diff[rng.integers(0,len(us),(2000,len(us)))].mean(1)
    name='ALL' if b is None else D['bosses'][b]
    out[name]={'starts':len(us),'win':float(kd[mb].sum()/md[mb].sum()),'nll_add':float(ll(pa)[mb].sum()/md[mb].sum()),'nll_set':float(ll(ps)[mb].sum()/md[mb].sum()),
      'gain':float(diff.mean()),'ci':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    print(name, {k_:(round(v,4) if isinstance(v,float) else v) for k_,v in out[name].items() if k_!='ci'}, [round(x,4) for x in out[name]['ci']])
json.dump(out,open('experiments/it10_diag/combo_additive_vs_set.json','w'),indent=1)
