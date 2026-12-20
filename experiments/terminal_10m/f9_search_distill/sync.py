import hashlib,subprocess,time,os
from pathlib import Path
from mac_metrics import publish

def report():
    try:
        print("metrics",publish(os.environ["F9_SSH_HOST"]))
    except (subprocess.SubprocessError,OSError) as exc:
        print("metrics unavailable",exc)

deadline=0
ids=set(map(int,Path("mac.ids").read_text().split()))
print("sync",os.getpid(),len(ids))
sent=Path("sent")
sent.mkdir(exist_ok=True)
while ids:
    if time.monotonic() >= deadline:
        report()
        deadline=time.monotonic()+30
    for k in sorted(ids):
        path=Path(f"data/{k:04}.gz")
        if not path.exists():
            continue
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        mark=sent/path.stem
        if not mark.exists():
            cmd=f"cd ~/projects/sts2-terminal-10m/target/f9_search_distill && PYTHONPATH=python ../../.venv/bin/python receive.py {k} {digest}"
            try:
                r=subprocess.run(["ssh","-oBatchMode=yes","-oConnectTimeout=8",os.environ["F9_SSH_HOST"],cmd],input=raw,stdout=subprocess.PIPE,timeout=45)
                if r.returncode or r.stdout.strip()!=digest.encode():
                    print("retry",k,r.returncode)
                    time.sleep(4)
                    break
            except (OSError,subprocess.TimeoutExpired) as e:
                print(e)
                time.sleep(4)
                break
            print("accepted",k,digest)
            mark.write_text(digest)
        if mark.read_text()!=digest:
            raise ValueError(k)
        ids.remove(k)
        break
    else:
        time.sleep(1)

report()
