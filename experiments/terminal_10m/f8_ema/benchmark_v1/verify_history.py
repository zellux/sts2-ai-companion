"""Run from the WSL training checkout. Check the stored EMA without exporting a new model."""
from hashlib import sha256
import json
from pathlib import Path
import torch

torch.set_num_threads(1)
monitor = Path("target/f8_eval/ppo")
run = Path("target/terminal_10m_f8")
history = []
for n in (100, 110, 120):
    path = monitor / f"history-{n}.pt"
    source = run / f"tier-{n}.pt"
    if not source.exists():
        source = monitor / f"{n}.pt"
    ck = torch.load(source, map_location="cpu", weights_only=True)
    assert (ck["settings"]["arm"], ck["updates"], ck["input_version"]) == ("F8", n, 3)
    assert ck["settings"]["vocabulary_sha256"] == "3f2d86d76c16cf45d91d52b0dfdfd24dbccda813dd01c5e28f5080e48ce5814b"
    raw = ck["model"]
    ema = torch.load(path, map_location="cpu", weights_only=True)["ema"]
    assert ema.keys() == raw.keys() and len(ema) == 125
    for key, value in raw.items():
        expected = torch.lerp(prev[key], value, .2) if n > 100 and value.is_floating_point() else value
        assert torch.equal(ema[key], expected), (n, key)
    record = json.loads((monitor/f"{n}.json").read_text())
    assert record["round"] == n and any(r["round"]==n and r.get("dev")==record.get("dev")
                                         for r in json.loads((run/"ppo.json").read_text()))
    history.append(dict(round=n, raw_path=str(source), raw_sha256=sha256(source.read_bytes()).hexdigest(),
                        history_path=str(path), history_sha256=sha256(path.read_bytes()).hexdigest(),
                        verified=len(ema), different_from_raw=sum(not torch.equal(x,raw[k]) for k,x in ema.items())))
    prev = ema
assert history[-1]["history_sha256"] == "8e16ce1c6ff85e83760e22ebcd5de2af5d56b7162767a7014eb8344ab0b3168f"
assert history[-1]["raw_sha256"] == "941c2cdd25d6d3d11d49af80194d43e6f22b3e4296e11175cd8a4828c3354a89"
print(json.dumps(history, indent=2))
