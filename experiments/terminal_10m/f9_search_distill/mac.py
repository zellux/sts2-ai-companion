import multiprocessing as mp
import os,sys
from pathlib import Path
import collect as c

if __name__ == "__main__":
    print("Mac collector",os.getpid(),sys.argv,flush=True)
    args=c.f7.preflight()
    Path("data").mkdir(exist_ok=True)
    ids=list(map(int,Path(sys.argv[1]).read_text().split()))
    with mp.get_context("spawn").Pool(int(sys.argv[2]),initializer=c.init,initargs=args) as pool:
        for _ in pool.imap_unordered(c.shard,ids):
            pass
