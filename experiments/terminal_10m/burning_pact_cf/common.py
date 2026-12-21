"""Shared setup for the Burning Pact combat counterfactual (F8-R120 parent, frozen).

The runtime (bridge with the combat_seed determinization hook, v3 encoder and input guard)
is reused read-only from target/f9_search_distill. Outputs go to target/burning_pact_cf.
"""
from hashlib import sha256
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / "target/f9_search_distill"
OUT = Path(os.environ.get("BPCF_OUT", ROOT / "target/burning_pact_cf"))
WEIGHT = ROOT / "target/terminal_10m_f8/tier-120.pt"
WEIGHT_SHA = "941c2cdd25d6d3d11d49af80194d43e6f22b3e4296e11175cd8a4828c3354a89"
CARD = "BURNING_PACT"
sys.path[:0] = [str(RUNTIME / "python")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

G = {}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def preflight():
    cwd = os.getcwd()
    os.chdir(RUNTIME)
    try:
        from sts2_rl.terminal_10m import f7
        return f7.preflight()
    finally:
        os.chdir(cwd)


def init(engine, contract, weight=None):
    """Load the frozen F8-R120 policy (and optionally a student) in this process."""
    from sts2_rl.terminal_10m import f7
    from sts2_rl.terminal_10m.model import RunTransformer
    from sts2_rl.terminal_10m.observation import RunEncoder
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    guard = f7.configure(engine, OUT)
    counter = [0]

    def audit(state):
        guard(state)
        counter[0] += 1
    audit.report = guard.report
    enc = RunEncoder(f6=True, event_offers=True, guard=audit)
    raw = WEIGHT.read_bytes()
    check(sha256(raw).hexdigest() == WEIGHT_SHA, "F8-R120 hash")
    p = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    cfg = p["settings"]
    check((cfg["arm"], p["updates"], p["input_version"], cfg["input_version"], cfg["vocabulary_sha256"],
           cfg["multi_head_goals"], cfg["gamma"]) == ("F8", 120, 3, 3, contract, [-101, -202, -102, -203, -1], .996),
          "F8 contract")
    model = RunTransformer(enc, num_value_heads=5)
    model.load_state_dict(p["model"], strict=True)
    model.eval().requires_grad_(False)
    G.update(enc=enc, model=model, guard=guard, checked=counter)
    if weight is not None:
        s = RunTransformer(enc, num_value_heads=5)
        s.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["model"], strict=True)
        G["student"] = s.eval().requires_grad_(False)
    return G


@torch.inference_mode()
def probs(states, which="model"):
    from sts2_rl.terminal_10m.observation import collate
    from sts2_rl.terminal_10m.env import legal_actions
    enc = G["enc"]
    dist, _ = G[which](collate([enc.encode(s) for s in states], torch.device("cpu")))
    return [np.asarray(row[:len(legal_actions(s))]) for row, s in zip(dist.probs.tolist(), states)]


def greedy(states, which="model"):
    return [int(p.argmax()) for p in probs(states, which)]
