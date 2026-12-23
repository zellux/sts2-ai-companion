"""Run in the isolated 4090 checkout before F11 training."""
import gzip
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sts2_rl.terminal_10m import ascension as a, checkpoint
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, collate

device = torch.device("cuda")
parent = Path("../f9_gamma1/boost/tier-1200.pt")


def build(cls):
    encoder = cls(f6=True, event_offers=True, v5=True)
    model = RunTransformer(encoder, num_value_heads=5, value_logits=True).to(device)
    return model, torch.optim.AdamW(model.parameters(), fused=True)


old, opt = build(RunEncoder)
new, adam = build(a.AscensionEncoder)
checkpoint.load(parent, old, opt, device)
cursor, step, settings = checkpoint.load(parent, new, adam, device, from_f10=True)
assert cursor == 1153536 and step == 1200
for x, y in zip(old.parameters(), new.parameters(), strict=True):
    for k, v in opt.state[x].items():
        w = adam.state[y][k]
        if v.shape != w.shape:
            assert y is new.projections["run"].weight and not w[:, -10:].count_nonzero()
            w = w[:, :-10]
        assert torch.equal(v, w)
with gzip.open("probes.gz", "rb") as f:
    rows = [x[0] for x in pickle.load(f)[:32]]
with torch.no_grad():
    p, v = old(collate(rows, device))
    batch = collate([a.append_level(dict(r), i % 11) for i, r in enumerate(rows)], device)
    q, u = new(batch)
    torch.testing.assert_close(p.logits, q.logits, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(v, u, atol=2e-5, rtol=1e-5)
    assert torch.equal(p.probs.argmax(-1), q.probs.argmax(-1))
    assert batch["run"].features[:, 0, -10:].sum(1).tolist() == [i % 11 for i in range(len(rows))]
with TemporaryDirectory() as folder:
    path = Path(folder) / "resume.pt"
    checkpoint.save(path, new, adam, device, next_seed=cursor, updates=0, settings=settings)
    restored, opt2 = build(a.AscensionEncoder)
    assert checkpoint.load(path, restored, opt2, device) == (cursor, 0, settings)
    for x, y in zip(new.parameters(), restored.parameters(), strict=True):
        assert torch.equal(x, y)
        assert all(torch.equal(t, opt2.state[y][k]) for k, t in adam.state[x].items())
for bad in [None, -1, 11, True, "5"]:
    try:
        a.check({"ascension": bad}, bad)
    except ValueError:
        continue
    raise AssertionError(bad)
print("PASS policy, value, AdamW, cumulative encoding, resume and invalid levels")
