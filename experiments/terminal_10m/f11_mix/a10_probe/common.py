import sys,json,time
from pathlib import Path
from contextlib import ExitStack
R=Path(__file__).resolve().parents[4];S=R/'target/f11_a10_probe'
sys.path[:0]=[str(R/'python'),str(R/'experiments/terminal_10m/f11_mix')]
import torch
torch.set_num_threads(1)
import evaluate as ev
ENG=S/'combat-bridge';ev.ROOT=S
w=torch.load(R/'target/f11_eval/policy/145.pt',map_location='cpu',weights_only=True)['model']
ev.init(ENG,w);enc=ev.encoder;model=ev.model
def fwd(states):
    pi,v=model(ev.collate([enc.encode(s) for s in states],ev.CPU));return pi,v.sigmoid()
isboss=lambda s:s['phase']=='combat' and s['act_index']==2 and s['combat']['room']=='Boss'
DONE=('victory','game_over')
