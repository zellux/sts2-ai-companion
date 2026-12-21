import sys,os,hashlib,gzip,pickle,tempfile
from pathlib import Path
k=int(sys.argv[1])
assert k in set(map(int,Path("mac.ids").read_text().split()))
dest=Path(f"data/{k:04}.gz")
raw=sys.stdin.buffer.read()
digest=hashlib.sha256(raw).hexdigest()
if digest != sys.argv[2]:
    raise ValueError("digest")
if dest.exists():
    if dest.read_bytes()!=raw:
        raise ValueError("conflict")
else:
    pools=pickle.loads(gzip.decompress(raw))
    assert len(pools)==3
    for group,rows in enumerate(pools):
        for x,p,a,i,t,score in rows:
            assert 0<=i<4 and 0<=a<len(p)==len(x["action"].features)
            assert (p.argmax()!=a)==(group==0)
    with tempfile.NamedTemporaryFile(dir="data",prefix=f".mac-{k}-") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name,dest)
    with open("mac.received","a") as f:
        print(k,digest,*map(len,pools),file=f)
print(digest)
