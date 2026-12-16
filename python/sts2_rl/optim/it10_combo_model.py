"""Iteration 10: do card / relic combinations matter? Additive vs interaction value models on combo data.

Reads `it10_combo_data` output (real Boss starts x random deck/relic edits, k wins out of n pure It-09 fights)
and fits three models of P(win | boss, deck, relics, HP):
  additive - per-boss logistic regression on card (kind x upgraded) counts, relic indicators and HP
             (no interactions between deck items)
  mlp      - same count features through a 2-layer MLP (interactions allowed, no set structure)
  set      - small set transformer: one token per card / relic + a boss token + an HP token, 2 attention
             layers, read out at the boss token (pairwise interactions are native)
Loss is the binomial log-likelihood of k of n. Held-out = starts from the dev harvest (split by run).
If `set`/`mlp` clearly beat `additive` on held-out NLL, combinations carry signal beyond single items.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it10_combo_model --data experiments/it10_data/combo_act23 \
      --out experiments/it10_diag/combo_model_act23.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .it10_combo_data import apply_edit

MAX_CARDS, MAX_RELICS = 54, 40


def load(data: Path):
    meta = json.loads((data / "meta.json").read_text())
    starts = json.loads((data / "starts.json").read_text())
    rows = [json.loads(l) for f in sorted(glob.glob(str(data / "shard_*.jsonl"))) for l in open(f)]
    rows = [r for r in rows if r["wins"]]
    bosses = meta["bosses"]
    cards = sorted({d["kind"] for c in starts for d in c["deck"]} | set(meta["card_pool"]))
    relics = sorted({r for c in starts for r in c["relics"]} | set(meta["relic_pool"]))
    ci = {k: i + 1 for i, k in enumerate(cards)}  # 0 = pad
    ri = {k: i + 1 for i, k in enumerate(relics)}
    n = len(rows)
    ctok = np.zeros((n, MAX_CARDS), np.int64)
    rtok = np.zeros((n, MAX_RELICS), np.int64)
    boss = np.zeros(n, np.int64)
    scal = np.zeros((n, 2), np.float32)
    k = np.zeros(n, np.float32)
    m = np.zeros(n, np.float32)
    dev = np.zeros(n, bool)
    sid = np.zeros(n, np.int64)
    for j, r in enumerate(rows):
        c = starts[r["sid"]]
        deck, rel = apply_edit(c, r["e"])
        t = [ci[d["kind"]] * 2 - 1 + int(d["upgraded"]) for d in deck][:MAX_CARDS]  # (kind, upgraded) -> 1..2K
        ctok[j, : len(t)] = t
        t = [ri[x] for x in rel][:MAX_RELICS]
        rtok[j, : len(t)] = t
        boss[j] = bosses.index(c["encounter"])
        scal[j] = (c["hp"] / max(1, c["max_hp"]), c["max_hp"] / 100.0)
        k[j], m[j] = sum(r["wins"]), len(r["wins"])
        dev[j] = c["split"] == "dev"
        sid[j] = r["sid"]
    return dict(meta=meta, cards=cards, relics=relics, bosses=bosses, ctok=ctok, rtok=rtok, boss=boss, scal=scal,
                k=k, m=m, dev=dev, sid=sid, rows=rows, starts=starts)


def counts(D):
    nc, nr = 2 * len(D["cards"]) + 1, len(D["relics"]) + 1
    n = len(D["k"])
    X = np.zeros((n, nc + nr), np.float32)
    np.add.at(X, (np.repeat(np.arange(n), MAX_CARDS), D["ctok"].ravel()), 1.0)
    np.add.at(X, (np.repeat(np.arange(n), MAX_RELICS), nc + D["rtok"].ravel()), 1.0)
    X[:, 0] = 0
    X[:, nc] = 0
    return X


class Additive(nn.Module):
    def __init__(self, nf, nb):
        super().__init__()
        self.w = nn.Embedding(nb, nf + 2)  # per-boss weights
        self.b = nn.Embedding(nb, 1)
        nn.init.zeros_(self.w.weight)

    def forward(self, X, S, B, **_):
        return (self.w(B) * torch.cat([X, S], 1)).sum(1) + self.b(B).squeeze(1)


class MLP(nn.Module):
    def __init__(self, nf, nb, h=256):
        super().__init__()
        self.be = nn.Embedding(nb, h)
        self.inp = nn.Linear(nf + 2, h)
        self.net = nn.Sequential(nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, X, S, B, **_):
        return self.net(self.inp(torch.cat([X, S], 1)) + self.be(B)).squeeze(1)


class SetModel(nn.Module):
    def __init__(self, ncard_tok, nrel, nb, d=64, layers=2, heads=4):
        super().__init__()
        self.ce = nn.Embedding(ncard_tok, d, padding_idx=0)
        self.re = nn.Embedding(nrel, d, padding_idx=0)
        self.typ = nn.Embedding(4, d)  # boss, hp, card, relic
        self.be = nn.Embedding(nb, d)
        self.se = nn.Linear(2, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, S, B, C, R, **_):
        t = torch.cat([(self.be(B) + self.typ.weight[0])[:, None], (self.se(S) + self.typ.weight[1])[:, None],
                       self.ce(C) + self.typ.weight[2], self.re(R) + self.typ.weight[3]], 1)
        pad = torch.cat([torch.zeros(len(B), 2, dtype=torch.bool), C == 0, R == 0], 1)
        return self.head(self.tf(t, src_key_padding_mask=pad)[:, 0]).squeeze(1)


def binom_nll(logit, k, m):
    return -(k * nn.functional.logsigmoid(logit) + (m - k) * nn.functional.logsigmoid(-logit))


def batches(idx, bs, rng):
    idx = idx[rng.permutation(len(idx))]
    for i in range(0, len(idx), bs):
        yield idx[i: i + bs]


def fit(name, model, T, tr, dv, epochs, lr, wd, bs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(tr) / bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best = (1e9, None, -1)
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for b in batches(tr, bs, rng):
            b = torch.from_numpy(b)
            loss = binom_nll(model(**{k: v[b] for k, v in T.items() if k not in ("k", "m")}), T["k"][b], T["m"][b])
            loss = loss.sum() / T["m"][b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        dl = evaluate(model, T, dv)
        print(f"{name} ep{ep} dev_nll={dl:.5f} {time.time() - t0:.0f}s", flush=True)
        if dl < best[0]:
            best = (dl, {k: v.clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    return best[0], best[2]


@torch.no_grad()
def predict(model, T, idx, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b = torch.from_numpy(idx[i: i + bs])
        out.append(model(**{k: v[b] for k, v in T.items() if k not in ("k", "m")}))
    return torch.cat(out)


def evaluate(model, T, idx):
    lg = predict(model, T, idx)
    b = torch.from_numpy(idx)
    return float(binom_nll(lg, T["k"][b], T["m"][b]).sum() / T["m"][b].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default="additive,mlp,set")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--save-dir", type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    D = load(args.data)
    X = counts(D)
    T = dict(X=torch.from_numpy(X), S=torch.from_numpy(D["scal"]), B=torch.from_numpy(D["boss"]),
             C=torch.from_numpy(D["ctok"]), R=torch.from_numpy(D["rtok"]), k=torch.from_numpy(D["k"]),
             m=torch.from_numpy(D["m"]))
    tr, dv = np.where(~D["dev"])[0], np.where(D["dev"])[0]
    nb = len(D["bosses"])
    print(f"rows={len(D['k'])} train={len(tr)} dev={len(dv)} feats={X.shape[1]} win={D['k'].sum() / D['m'].sum():.3f}")

    # reference points: per-boss constant, and per-start oracle constant (upper bound for the start effect)
    rep = {"rows": len(D["k"]), "train": len(tr), "dev": len(dv), "bosses": D["bosses"], "models": {}}
    p_b = {b: D["k"][tr][D["boss"][tr] == b].sum() / D["m"][tr][D["boss"][tr] == b].sum() for b in range(nb)}
    lg = torch.tensor([math.log(p_b[b] / (1 - p_b[b])) for b in D["boss"][dv]], dtype=torch.float32)
    rep["models"]["boss_const"] = {"dev_nll": float(binom_nll(lg, T["k"][dv], T["m"][dv]).sum() / T["m"][dv].sum())}

    cfg = {"additive": (lambda: Additive(X.shape[1], nb), 3e-2, 1e-4, 1024),
           "mlp": (lambda: MLP(X.shape[1], nb), 1e-3, 1e-2, 512),
           "set": (lambda: SetModel(2 * len(D["cards"]) + 1, len(D["relics"]) + 1, nb), 1e-3, 1e-2, 512)}
    preds = {}
    for name in args.models.split(","):
        mk, lr, wd, bs = cfg[name]
        model = mk()
        nll, ep = fit(name, model, T, tr, dv, args.epochs, lr, wd, bs, seed=0)
        p = torch.sigmoid(predict(model, T, dv)).numpy()
        preds[name] = p
        rep["models"][name] = {"dev_nll": nll, "best_epoch": ep,
                               "params": sum(x.numel() for x in model.parameters())}
        print(name, rep["models"][name], flush=True)
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save_dir / f"{name}.pt")
    # paired per-start comparison of held-out NLL (bootstrap over starts, since variants of one start correlate)
    kd, md, sd = D["k"][dv], D["m"][dv], D["sid"][dv]
    us, inv = np.unique(sd, return_inverse=True)
    per = {}
    for name, p in preds.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = -(kd * np.log(p) + (md - kd) * np.log(1 - p))
        per[name] = np.bincount(inv, ll) / np.bincount(inv, md)
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(us), (2000, len(us)))
    rep["paired_vs_additive"] = {}
    for name in preds:
        if name == "additive" or "additive" not in per:
            continue
        diff = per["additive"] - per[name]  # >0 = better than additive
        bs_ = diff[boot].mean(1)
        rep["paired_vs_additive"][name] = {"nll_gain": float(diff.mean()),
                                           "ci95": [float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]}
    # per-boss dev NLL
    rep["per_boss"] = {}
    for b, bn in enumerate(D["bosses"]):
        mb = D["boss"][dv] == b
        row = {"n": int(mb.sum()), "win": float(kd[mb].sum() / md[mb].sum())}
        for name, p in preds.items():
            p = np.clip(p[mb], 1e-6, 1 - 1e-6)
            row[name] = float(-(kd[mb] * np.log(p) + (md[mb] - kd[mb]) * np.log(1 - p)).sum() / md[mb].sum())
        rep["per_boss"][bn] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("models", "paired_vs_additive")}, indent=1))


if __name__ == "__main__":
    main()
