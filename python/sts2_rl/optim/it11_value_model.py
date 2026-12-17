"""Iteration 11: train the run-value function V(run state) on simulated runs (it11_value_data).

Architecture: the macro network's state branch (relic / potion embeddings + state MLP over the encoder's
state_vec, which already holds deck composition, HP, gold, act, phase and Boss), warm-started from the
It-10 macro checkpoint, with two heads:
  win   - logit of P(victory)                        (BCE)
  floor - final total floor / 55                     (MSE)
Split by run (10% held out). Reports held-out AUC / Brier for victory, R^2 for floor, the same metrics
for the It-10 PPO critic (shaped returns, a reference only), and calibration by act.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_value_model --data experiments/it11_data/value_v1 \
      --out experiments/it11_value/v1
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..protocol import ROOT
from ..stage5.model import MacroCandidateActorCritic, _masked_mean_max

INIT = ROOT / "experiments" / "it10_macro" / "cards_from_it08_seed_2" / "last.pt"
FLOOR_NORM = 55.0


class RunValueNet(nn.Module):
    def __init__(self, spec: dict[str, int], state_hidden: int = 224):
        super().__init__()
        base = MacroCandidateActorCritic(spec, state_hidden=state_hidden, cand_hidden=96)
        self.spec = dict(spec)
        self.relic_emb, self.potion_emb = base.relic_emb, base.potion_emb
        self.relic_proj, self.potion_proj, self.state_enc = base.relic_proj, base.potion_proj, base.state_enc
        self.critic = base.value_head  # kept for the reference metric, not trained
        self.head = nn.Sequential(nn.Linear(state_hidden, 128), nn.SiLU(), nn.Linear(128, 2))
        self._base = [base]  # not a submodule

    def trunk(self, state_vec, relic_ids, potion_ids):
        r = _masked_mean_max(self.relic_proj(self.relic_emb(relic_ids)), relic_ids > 0)
        p = _masked_mean_max(self.potion_proj(self.potion_emb(potion_ids)), potion_ids > 0)
        return self.state_enc(torch.cat([state_vec, r, p], -1))

    def forward(self, state_vec, relic_ids, potion_ids):
        out = self.head(self.trunk(state_vec, relic_ids, potion_ids))
        return out[:, 0], out[:, 1]  # win logit, floor (normalized)


def load_data(path: Path):
    parts = [np.load(f) for f in sorted(glob.glob(str(path / "shard_*.npz")))]
    sv, rel, pot, vic, flo, act, fl, rid = [], [], [], [], [], [], [], []
    off = 0
    for d in parts:
        ri = d["run_idx"].astype(np.int64)
        sv.append(d["state_vec"]); rel.append(d["relic_ids"]); pot.append(d["potion_ids"])
        vic.append(d["victory"][ri]); flo.append(d["final_floor"][ri]); act.append(d["act"]); fl.append(d["floor"])
        rid.append(ri + off)
        off += len(d["victory"])
    cat = np.concatenate
    return dict(sv=torch.from_numpy(cat(sv).astype(np.float32)), rel=torch.from_numpy(cat(rel).astype(np.int64)),
                pot=torch.from_numpy(cat(pot).astype(np.int64)), win=torch.from_numpy(cat(vic).astype(np.float32)),
                floor=torch.from_numpy(cat(flo).astype(np.float32) / FLOOR_NORM), act=cat(act), cur_floor=cat(fl),
                run=cat(rid), n_runs=off)


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg))


@torch.no_grad()
def predict(model, D, idx, bs=8192):
    model.eval()
    w, f, c = [], [], []
    for i in range(0, len(idx), bs):
        b = torch.from_numpy(idx[i: i + bs])
        h = model.trunk(D["sv"][b], D["rel"][b], D["pot"][b])
        o = model.head(h)
        w.append(torch.sigmoid(o[:, 0])); f.append(o[:, 1]); c.append(model.critic(h).squeeze(-1))
    return torch.cat(w).numpy(), torch.cat(f).numpy(), torch.cat(c).numpy()


def metrics(D, idx, pw, pf, pc=None):
    y = D["win"][idx].numpy(); fy = D["floor"][idx].numpy()
    out = {"n": len(idx), "win_rate": float(y.mean()), "auc": auc(y, pw), "brier": float(np.mean((pw - y) ** 2)),
           "brier_base": float(np.mean((y.mean() - y) ** 2)),
           "floor_r2": float(1 - np.mean((pf - fy) ** 2) / np.var(fy))}
    if pc is not None:
        out["critic_auc"] = auc(y, pc)
    out["by_act"] = {}
    for a in (0, 1, 2):
        m = D["act"][idx] == a
        if m.sum() > 100 and 0 < y[m].sum() < m.sum():
            out["by_act"][a] = {"n": int(m.sum()), "win": float(y[m].mean()), "pred": float(pw[m].mean()),
                                "auc": auc(y[m], pw[m]), "critic_auc": auc(y[m], pc[m]) if pc is not None else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--floor-w", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    D = load_data(args.data)
    ck = torch.load(INIT, map_location="cpu", weights_only=False)
    model = RunValueNet(ck["spec"])
    base = model._base[0]
    base.load_state_dict(ck["model_state_dict"])
    rng = np.random.default_rng(0)
    dev_runs = rng.random(D["n_runs"]) < 0.1
    dv = np.where(dev_runs[D["run"]])[0]
    tr = np.where(~dev_runs[D["run"]])[0]
    print(f"samples={len(D['run'])} runs={D['n_runs']} train={len(tr)} dev={len(dv)} win={D['win'].mean():.4f}", flush=True)
    pw, pf, pc = predict(model, D, dv)
    rep = {"init": metrics(D, dv, pw, pf, pc)}
    print("init critic auc", round(rep["init"]["critic_auc"], 4), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bs = 2048
    steps = args.epochs * math.ceil(len(tr) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    bce = nn.BCEWithLogitsLoss()
    best = (1e9, None)
    for ep in range(args.epochs):
        model.train()
        perm = tr[rng.permutation(len(tr))]
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i: i + bs])
            wl, fl = model(D["sv"][b], D["rel"][b], D["pot"][b])
            loss = bce(wl, D["win"][b]) + args.floor_w * ((fl - D["floor"][b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        pw, pf, pc = predict(model, D, dv)
        m = metrics(D, dv, pw, pf, pc)
        print(f"ep{ep} auc={m['auc']:.4f} brier={m['brier']:.5f} (base {m['brier_base']:.5f}) floor_r2={m['floor_r2']:.3f} "
              + " ".join(f"A{a+1}:auc={v['auc']:.3f},pred={v['pred']:.3f},win={v['win']:.3f}" for a, v in m["by_act"].items()), flush=True)
        if m["brier"] < best[0]:
            best = (m["brier"], {k: v.clone() for k, v in model.state_dict().items()}, ep, m)
    model.load_state_dict(best[1])
    rep["best_epoch"], rep["dev"] = best[2], best[3]
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"spec": ck["spec"], "state_dict": model.state_dict(), "floor_norm": FLOOR_NORM}, args.out / "value.pt")
    (args.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep["dev"][k] for k in ("auc", "critic_auc", "brier", "brier_base", "floor_r2")}, indent=1))


if __name__ == "__main__":
    main()
