"""Use the verified V1 comparator, changing only the model source."""
from pathlib import Path
from hashlib import sha256
s=Path("../f9_v1/run.py").read_text()
assert sha256(s.encode()).hexdigest()=="539e9c89b0388cebbb9862a916d9f62ac041b29e840d2fce635aee7822db7103"
s=s[:s.index("WEIGHTS =")] + '''WEIGHTS = {"EMA-120": (Path("history-120.pt"), "8e16ce1c6ff85e83760e22ebcd5de2af5d56b7162767a7014eb8344ab0b3168f")}
''' + s[s.index("CPU ="):]
s=s[:s.index('        if key == "F9A-186"')] + '''        raw = Path("../terminal_10m_f8/tier-120.pt")
        if sha256(raw.read_bytes()).hexdigest()!="941c2cdd25d6d3d11d49af80194d43e6f22b3e4296e11175cd8a4828c3354a89":
            raise ValueError("raw identity")
        parent = torch.load(raw,map_location="meta",weights_only=True)
        cfg = parent["settings"]
        if (cfg["arm"],parent["updates"],cfg["vocabulary_sha256"],parent["input_version"],cfg["gamma"],cfg["multi_head_goals"])!=("F8",120,digest,3,.996,[-101,-202,-102,-203,-1]):
            raise ValueError("contract")
        enc = RunEncoder(f6=True,event_offers=True,guard=guard if strict else None)
        model = RunTransformer(enc,num_value_heads=5)
        model.load_state_dict(payload["ema"],strict=True)
        MODELS[key] = model.eval(),enc


''' + s[s.index("def predict"):]
Path("run.py").write_text(s)
