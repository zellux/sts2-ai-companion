"""Iteration 11 follow-up: function-preserving 2x widening of the macro network (Net2Wider by duplication).

Every hidden unit of the state encoder (224 -> 448) and candidate encoder (96 -> 192) is duplicated and the
outgoing weights are halved. Because each LayerNorm sees an exact duplicate of its input vector, its mean and
variance are unchanged, so the widened network computes the same function (checked on logged observations).
Small noise on the duplicated incoming weights then breaks the symmetry so the copies can specialise.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_widen \
      --src experiments/it11_macro/distill_v5_r5/last.pt --out experiments/it11_macro/wide_r5/last.pt
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import torch

from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage5.model import MacroCandidateActorCritic


def widen(sd: dict, S: int, C: int, noise: float, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    gs = torch.cat([torch.arange(S), torch.arange(S)])
    gc = torch.cat([torch.arange(C), torch.arange(C)])
    out = dict(sd)

    def jitter(w):
        return w + noise * w.std() * torch.randn(w.shape, generator=g)

    # state encoder
    out["state_enc.0.weight"] = jitter(sd["state_enc.0.weight"][gs])
    out["state_enc.0.bias"] = sd["state_enc.0.bias"][gs]
    for k in ("state_enc.1.weight", "state_enc.1.bias", "state_enc.4.weight", "state_enc.4.bias"):
        out[k] = sd[k][gs]
    out["state_enc.3.weight"] = jitter(sd["state_enc.3.weight"][gs][:, gs] / 2)
    out["state_enc.3.bias"] = sd["state_enc.3.bias"][gs]
    # value head reads the state embedding
    out["value_head.0.weight"] = sd["value_head.0.weight"][:, gs] / 2
    # candidate encoder
    out["cand_enc.0.weight"] = jitter(sd["cand_enc.0.weight"][gc])
    out["cand_enc.0.bias"] = sd["cand_enc.0.bias"][gc]
    for k in ("cand_enc.1.weight", "cand_enc.1.bias"):
        out[k] = sd[k][gc]
    # scorer input = [state (S) | candidate (C) | context mean (C) | context max (C)]
    w = sd["scorer.0.weight"]
    parts = [w[:, :S][:, gs], w[:, S:S + C][:, gc], w[:, S + C:S + 2 * C][:, gc], w[:, S + 2 * C:S + 3 * C][:, gc]]
    out["scorer.0.weight"] = torch.cat(parts, 1) / 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--noise", type=float, default=0.01, help="symmetry-breaking noise, in units of each weight's std")
    ap.add_argument("--check-data", type=Path, default=Path("experiments/it11_data/search_v7"))
    args = ap.parse_args()
    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    S, C = int(cfg["state_hidden"]), int(cfg["cand_hidden"])
    small = MacroCandidateActorCritic(ck["spec"], state_hidden=S, cand_hidden=C).eval()
    small.load_state_dict(ck["model_state_dict"])
    big = MacroCandidateActorCritic(ck["spec"], state_hidden=2 * S, cand_hidden=2 * C).eval()
    exact = MacroCandidateActorCritic(ck["spec"], state_hidden=2 * S, cand_hidden=2 * C).eval()
    exact.load_state_dict(widen(ck["model_state_dict"], S, C, 0.0, 0))
    big.load_state_dict(widen(ck["model_state_dict"], S, C, args.noise, 0))

    d = np.load(sorted(glob.glob(str(args.check_data / "shard_*.npz")))[0])
    obs = {k: torch.from_numpy(d[k][:2000].astype(np.float32) if d[k].dtype == np.float16 else d[k][:2000]) for k in MACRO_OBS_KEYS}
    with torch.no_grad():
        p0 = torch.softmax(small.forward_dict(obs)[0], -1)
        pe = torch.softmax(exact.forward_dict(obs)[0], -1)
        pn = torch.softmax(big.forward_dict(obs)[0], -1)
    print(f"params {small.count_parameters():,} -> {big.count_parameters():,}")
    print(f"exact widening: max |dp| {float((pe - p0).abs().max()):.2e}, top-1 agree {float((pe.argmax(-1) == p0.argmax(-1)).float().mean()):.4f}")
    print(f"with noise {args.noise}: max |dp| {float((pn - p0).abs().max()):.2e}, top-1 agree {float((pn.argmax(-1) == p0.argmax(-1)).float().mean()):.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": big.state_dict(), "spec": ck["spec"],
                "config": {**cfg, "state_hidden": 2 * S, "cand_hidden": 2 * C, "stage": "it11-widened",
                           "widened_from": str(args.src), "widen_noise": args.noise}}, args.out)


if __name__ == "__main__":
    main()
