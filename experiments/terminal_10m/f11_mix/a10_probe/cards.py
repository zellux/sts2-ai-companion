# From first Act 3 map at A10: append two cards, same reseeded worlds
from common import *
shard=int(sys.argv[1]);t0=time.time();K=2
IDS=dict(ShrugItOff='SHRUG_IT_OFF',Impervious='IMPERVIOUS',FlameBarrier='FLAME_BARRIER',Taunt='TAUNT',PommelStrike='POMMEL_STRIKE')
ARMS=dict(none=[],shrug=['ShrugItOff']*2,block=['Impervious','FlameBarrier'],taunt=['Taunt']*2,pommel=['PommelStrike']*2)
rows=[]
with torch.inference_mode(),ExitStack() as st:
    E=[st.enter_context(ev.combat.Combat()) for _ in range(16)]
    X={i:e.run_reset(f"F11DIAG{shard*16+i:06}",ascension=10,swap_potions=True) for i,e in enumerate(E)};J={}
    while X:
        ks=list(X);pi,_=fwd([X[k] for k in ks])
        for k,x in zip(ks,pi.logits.argmax(-1).tolist()):
            s=X[k]
            if s['phase']=='map' and s['act_index']==2:E[k].run_save('m');J[k]=[(a,j) for a in ARMS for j in range(K)];del X[k];continue
            t=E[k].run_step(x);enc.advance(s,t,x)
            if t['phase'] in DONE:del X[k]
            else:X[k]=t
    A={}
    def start(k):
        if not J[k]:A.pop(k,None);return
        a,j=J[k].pop();e=E[k];s=e.run_load('m');e.run_reseed(9000+j)
        s=e.run_deck_probe([dict(id=IDS[c]) for c in ARMS[a]]);A[k]=[s,dict(seed=shard*16+k,arm=a,j=j,b=[])]
    for k in list(J):start(k)
    while A:
        ks=list(A);pi,_=fwd([A[k][0] for k in ks])
        for k,x in zip(ks,pi.logits.argmax(-1).tolist()):
            s,r=A[k]
            if isboss(s) and (not r['b'] or r['b'][-1][0]!=s['combat']['encounter']):r['b'].append((s['combat']['encounter'],s['hp']/s['max_hp']))
            t=E[k].run_step(x);enc.advance(s,t,x)
            if t['phase'] in DONE:r['win']=t['phase']=='victory';r['floor']=t['total_floor'];rows.append(r);start(k)
            else:A[k][0]=t
(S/f'cards-{shard}.json').write_text(json.dumps(rows));print('cards',shard,len(J),round(time.time()-t0))
