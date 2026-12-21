"""Cross-check paired counts directly against the per-job outputs."""
import json
from pathlib import Path
from collections import Counter
from hashlib import sha256

d=Path('scores')
r=json.loads(Path('comparison.json').read_text())
models=['F8-120','F9A-186']
ref,student=models
def contrast(key):
    return r['paired'][key][student+' vs '+ref]

def verify_pairs(key,pairs):
    c=Counter(pairs)
    a=contrast(key)
    assert (a['higher'],a['lower'])==(c[0,1],c[1,0]),key
    assert abs(a['delta']-(c[0,1]-c[1,0])/sum(c.values()))<1e-10,key

def games(model):
    files=sorted(d.glob('A-'+model+'-*.json'))
    assert len(files)==250
    out={}
    for f in files:
        data=json.loads(f.read_text())
        offset=int(f.stem.split('-')[-1])
        assert len(data)==8
        assert {x['seed'] for x in data}=={f'QB1FULL{i:06}' for i in range(offset,offset+8)}
        for x in data:
            assert not x['errors'] and x['checked']<=2500
            assert x['end']!='limit' or x['checked']==2500
            out[x['seed']]=x
    assert len(out)==2000
    return out

parent,child=map(games,models)
shared=[s for s in parent if 'limit' not in (parent[s]['end'],child[s]['end'])]
assert len(shared)==r['shared_games']
verify_pairs('A-pass3',[(parent[s]['end']=='victory',child[s]['end']=='victory') for s in shared])
roots=[x for p in d.glob('roots-*.json') for x in json.loads(p.read_text())]
assert len({x['key'] for x in roots})==len(roots)==5000
assert Counter(x['panel'] for x in roots)=={'D':2000,'E':2000,'F':1000}
for kind in ('boss1','boss2','boss3','all'):
    verify_pairs('D-'+('survived' if kind=='all' else kind),
                 [tuple(int(x['data'][m]['end']!='game_over') for m in models)
                  for x in roots if x['panel']=='D' and (kind=='all' or x['kind']==kind)])
assert not r['refreshed']['D']
for m,ck in zip(models,('../terminal_10m_f8/tier-120.pt','../f9_search_distill/epoch-3.pt')):
    assert sha256(Path(ck).read_bytes()).hexdigest()==r['config']['models'][m]
    raw=json.loads((d/f'C-{m}.json').read_text())
    assert sum(v['miss'] is None for v in raw.values())==r['models'][m]['C']['all']['complete']
    assert sum(x['wins'] for x in r['models'][m]['fixed_bosses'].values())==round(450*r['models'][m]['D']['boss3']['survived'])
print('Validated V1 A-F',r['shared_games'],contrast('A-pass3'),r['checks'])
