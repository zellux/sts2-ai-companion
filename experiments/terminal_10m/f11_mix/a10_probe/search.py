# From pre-boss1 A10 states: greedy vs A10-value search inside Act 3 boss 1 (same reseeded world)
from common import *
shard=int(sys.argv[1]);t0=time.time()
def look(e,s,ch,step):
    e.run_save('look');W=4;n=len(ch)*W;e.runs_fork('look',n)
    cmds=[dict(index=ch[j//W],combat_seed=710009+101*step+j%W) for j in range(n)];par=[s]*n;sc=[None]*n
    for d in range(10):
        nx=e.runs_step(cmds);live=[]
        for j,c in enumerate(cmds):
            if c is None:continue
            t=nx[j]
            if t['phase']=='game_over':sc[j]=0.
            elif t['phase']=='victory':sc[j]=1.
            else:
                enc.advance(par[j],t,c['index']);live.append(j)
        if not live:break
        pi,v=fwd([nx[j] for j in live]);g=pi.logits.argmax(-1).tolist();cmds=[None]*n
        for j,a,val in zip(live,g,v[:,-1].tolist()):
            if d==9 or not isboss(nx[j]):sc[j]=val
            else:cmds[j]=dict(index=a)
        par=nx
        if not any(cmds):break
    return [sum(sc[i*W:(i+1)*W])/W for i in range(len(ch))]
rows=[]
with torch.inference_mode(),ExitStack() as st:
    E=[st.enter_context(ev.combat.Combat()) for _ in range(16)]
    X={i:e.run_reset(f"F11DIAG{shard*16+i:06}",ascension=10,swap_potions=True) for i,e in enumerate(E)};ready=[]
    while X:
        ks=list(X);pi,_=fwd([X[k] for k in ks])
        for k,x in zip(ks,pi.logits.argmax(-1).tolist()):
            s=X[k]
            if isboss(s):ready.append(k);del X[k];continue
            if s['phase']=='map' and s['act_index']==2:E[k].run_save('m')
            t=E[k].run_step(x);enc.advance(s,t,x)
            if t['phase'] in DONE:del X[k]
            else:X[k]=t
    for arm in ('greedy','search'):
        A={}
        for k in ready:
            s=E[k].run_load('m');E[k].run_reseed(9000);s=E[k]._request(op='run_set_hp',frac=s['hp']/s['max_hp']);A[k]=[s,dict(seed=shard*16+k,arm=arm,b=[],n=0,o=0)]
        while A:
            ks=list(A);pi,v=fwd([A[k][0] for k in ks])
            for i,k in enumerate(ks):
                s,r=A[k];p=pi.probs[i];x=int(p.argmax())
                if isboss(s):
                    if not r['b'] or r['b'][-1][0]!=s['combat']['encounter']:r['b'].append((s['combat']['encounter'],s['hp']/s['max_hp'],len(s['potions'])))
                    if arm=='search' and len(r['b'])==1:
                        ch=[c for c in p.topk(min(4,int((p>0).sum()))).indices.tolist() if p[c]>.003]
                        if len(ch)>1:
                            q=look(E[k],s,ch,r['n']);r['n']+=1;b=max(range(len(ch)),key=lambda j:q[j]+1e-3*float(p[ch[j]]))
                            r['o']+=ch[b]!=x;x=ch[b]
                t=E[k].run_step(x);enc.advance(s,t,x)
                if t['phase'] in DONE:r['win']=t['phase']=='victory';rows.append(r);del A[k]
                else:A[k][0]=t
(S/f'search-{shard}.json').write_text(json.dumps(rows));print('search',shard,len(ready),round(time.time()-t0))
