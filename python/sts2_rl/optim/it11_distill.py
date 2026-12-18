"""Iteration 11: distill the macro rollout search into the macro policy (one expert-iteration step).

Data: searched decisions logged by it11_search_data.py (network-controlled screens only).
Student = It-10 macro (warm start); teacher anchor = frozen copy of the same network.
  loss = w * CE(student, search choice) + beta * KL(teacher || student)
with w = override_w on decisions where the search overrode the policy, 1 elsewhere. Split by run.
Saves <out>/last.pt in the usual macro checkpoint format (exportable with export_7f_macro_onnx).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_distill --data experiments/it11_data/search_v1 --out experiments/it11_macro/distill_v1
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..protocol import ROOT
from ..stage4.protocol import MACRO_OBS_KEYS
from ..stage5.model import MacroCandidateActorCritic

INIT = ROOT / "experiments" / "it10_macro" / "cards_from_it08_seed_2" / "last.pt"


def load_data(d: Path, extra_keys=()):
    parts = [np.load(p) for p in sorted(d.glob("shard_*.npz"))]
    keys = list(MACRO_OBS_KEYS) + ["pol", "choice", "net", "phase", "run", "q", "se", "cand"] + list(extra_keys)
    out, off = {k: [] for k in keys}, 0
    for p in parts:
        for k in keys:
            v = p[k]
            out[k].append(v + off if k == "run" else v)
        off += int(p["run"].max()) + 1 if len(p["run"]) else 0
    return {k: np.concatenate(v) for k, v in out.items()}


def batch(D, idx):
    b = {}
    for k in MACRO_OBS_KEYS:
        v = D[k][idx]
        if v.dtype == np.float16:
            v = v.astype(np.float32)
        b[k] = torch.from_numpy(v)
    return b


def main(init=INIT, prepare=None, stage="it11-distill", anchor_mask=None, validate=None,
         target_fn=None, extra_keys=(), argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--override-w", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase-w", default="", help="per-screen CE weight, e.g. map=5,rest_site=3")
    ap.add_argument("--init", type=Path, default=init, help="student warm start and KL anchor checkpoint")
    args = ap.parse_args(argv)
    if validate is not None:
        for data in args.data:
            validate(data)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    Ds = [load_data(d, extra_keys) for d in args.data]
    off, D = 0, {k: [] for k in Ds[0]}
    for d in Ds:
        for k, v in d.items():
            D[k].append(v + off if k == "run" else v)
        off += int(d["run"].max()) + 1
    D = {k: v[0] if len(v) == 1 else np.concatenate(v) for k, v in D.items()}
    del Ds, d
    keep = np.where(D["net"])[0]
    D = {k: v[keep] for k, v in D.items()}
    targets = target_fn(D, args) if target_fn else None
    runs = np.unique(D["run"])
    val_runs = set(rng.choice(runs, size=max(1, len(runs) // 10), replace=False).tolist())
    is_val = np.array([r in val_runs for r in D["run"]])
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]
    ovr = D["choice"] != D["pol"]
    from .it11_search_data import PHASES
    pw = np.ones(len(ovr), np.float32)
    for kv in filter(None, args.phase_w.split(",")):  # e.g. map=5,rest_site=3: extra CE weight per screen type
        k, _, v = kv.partition("=")
        pw[D["phase"] == PHASES.index(k)] = float(v)
    print(f"decisions {len(D['pol'])} (net-controlled), overrides {ovr.mean():.3f}; train {len(tr)} val {len(va)}", flush=True)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    if prepare is not None:
        ck = prepare(ck)
    cfg = ck["config"]
    model = MacroCandidateActorCritic(ck["spec"], state_hidden=int(cfg["state_hidden"]), cand_hidden=int(cfg["cand_hidden"]))
    model.load_state_dict(ck["model_state_dict"])
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    def run_epoch(idx, train: bool):
        model.train(train)
        tot = {"loss": 0.0, "kl": 0.0, "acc_all": 0.0, "acc_ovr": 0.0, "n_ovr": 0, "keep_pol": 0.0, "n": 0}
        order = rng.permutation(idx) if train else idx
        for s in range(0, len(order), args.bs):
            ii = order[s:s + args.bs]
            b = batch(D, ii)
            y = torch.from_numpy(D["choice"][ii].astype(np.int64))
            o = torch.from_numpy(ovr[ii])
            with torch.set_grad_enabled(train):
                lg, _ = model.forward_dict(b)
                with torch.no_grad():
                    mask = b["action_mask"] if anchor_mask is None else anchor_mask(b)
                    tl, _ = teacher.forward_dict(dict(b, action_mask=mask))
                logp = F.log_softmax(lg, -1)
                tp = F.softmax(tl, -1)
                anchor_logp = logp if anchor_mask is None else F.log_softmax(lg.masked_fill(~mask, -1e9), -1)
                kl = (tp * (F.log_softmax(tl, -1) - anchor_logp)).masked_fill(~mask, 0).sum(-1)
                w = torch.where(o, torch.full_like(kl, args.override_w), torch.ones_like(kl)) * torch.from_numpy(pw[ii])
                if targets is None:
                    ce = -logp.gather(1, y[:, None]).squeeze(1)
                else:
                    ce = -(torch.from_numpy(targets[ii]) * logp.masked_fill(~b["action_mask"], 0)).sum(-1)
                loss = (w * ce).mean() + args.beta * kl.mean()
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            am = lg.argmax(-1)
            tot["loss"] += float(loss.detach()) * len(ii)
            tot["kl"] += float(kl.detach().sum())
            tot["acc_all"] += float((am == y).sum())
            tot["acc_ovr"] += float(((am == y) & o).sum())
            tot["n_ovr"] += int(o.sum())
            pol = torch.from_numpy(D["pol"][ii].astype(np.int64))
            tot["keep_pol"] += float(((am == pol) & ~o).sum())
            tot["n"] += len(ii)
        n = tot["n"]
        return {"loss": tot["loss"] / n, "kl": tot["kl"] / n, "acc_all": tot["acc_all"] / n,
                "acc_override": tot["acc_ovr"] / max(1, tot["n_ovr"]),
                "keep_policy_nonoverride": tot["keep_pol"] / max(1, n - tot["n_ovr"])}

    hist = [{"epoch": 0, "val": run_epoch(va, False)}]
    print("epoch 0", hist[-1]["val"], flush=True)
    for ep in range(1, args.epochs + 1):
        trm = run_epoch(tr, True)
        vam = run_epoch(va, False)
        hist.append({"epoch": ep, "train": trm, "val": vam})
        print(f"epoch {ep}", {k: round(v, 4) for k, v in vam.items()}, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "spec": ck["spec"],
                "config": {**cfg, "stage": stage, "init_ckpt": str(args.init),
                           "data": [str(d) for d in args.data], **{k: v for k, v in vars(args).items() if k not in ("data", "out", "init")}}},
               args.out / "last.pt")
    (args.out / "report.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "n_train": len(tr), "n_val": len(va), "history": hist}, indent=1) + "\n")

    return args


if __name__ == "__main__":
    main()
