"""Iteration 9: distill reproducible search into the combat policy (one round of expert iteration).

Data: `it09_search_targets` shards (real Elite/Boss starts, Combat v5 + search teacher).
Loss on each decision:
  CE(new_logits, search_action) * w      (w = override_weight where search overrode the prior, else 1)
  + kl_coef * KL(old_policy || new_policy)  (anti-forgetting: hallway fights are not in this data)
  + v_coef * (new_value - old_value)^2      (keeps the critic that search uses at its leaves)
Train/val split by fight. Same model size; init from Combat v5 (`stage7g_combat/seed_0/last.pt`).

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it09_distill --data experiments/it09_data/targets_train --seed 0
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..protocol import ROOT
from ..stage2.env import OBS_KEYS
from ..stage7_opt.export_7c import load_7c_combat_checkpoint

INIT = ROOT / "experiments" / "stage7g_combat" / "seed_0" / "last.pt"
OUT_ROOT = ROOT / "experiments" / "it09_combat"


def load_shards(data_dir: Path):
    parts = [np.load(p) for p in sorted(glob.glob(str(data_dir / "shard_*.npz")))]
    obs = {k: np.concatenate([p[f"obs_{k}"] for p in parts]) for k in OBS_KEYS}
    meta = {k: np.concatenate([p[k] for p in parts]) for k in ("case", "searched", "target", "prior_top", "act", "boss", "won",
                                                               "cand_idx", "cand_val")}
    return obs, meta


def _batch(obs, idx):
    return [torch.from_numpy(obs[k][idx]) for k in OBS_KEYS]


@torch.no_grad()
def _old_outputs(model, obs, bs=1024):
    n = len(obs["action_mask"])
    logits, vals = [], []
    for s in range(0, n, bs):
        lg, v = model(*_batch(obs, np.arange(s, min(n, s + bs))))
        logits.append(lg)
        vals.append(v)
    return torch.cat(logits), torch.cat(vals)


@torch.no_grad()
def _val_metrics(model, obs, meta, idx, bs=1024, gap=None):
    agree, agree_no, n_no, agree_ov, n_ov, agree_hi, n_hi = 0, 0, 0, 0, 0, 0, 0
    for s in range(0, len(idx), bs):
        b = idx[s : s + bs]
        lg, _ = model(*_batch(obs, b))
        pred = lg.argmax(-1).numpy()
        tgt = meta["target"][b]
        ov = meta["searched"][b] & (meta["target"][b] != meta["prior_top"][b])
        no = ~ov
        agree += int((pred == tgt).sum())
        agree_no += int((pred[no] == tgt[no]).sum())
        n_no += int(no.sum())
        agree_ov += int((pred[ov] == tgt[ov]).sum())
        n_ov += int(ov.sum())
        if gap is not None:
            hi = ov & (gap[b] >= 0.10)
            agree_hi += int((pred[hi] == tgt[hi]).sum())
            n_hi += int(hi.sum())
    out = {
        "agree": agree / max(1, len(idx)),
        "agree_non_ov": agree_no / max(1, n_no),
        "agree_override": agree_ov / max(1, n_ov),
        "n_override": n_ov,
    }
    if gap is not None:
        out["agree_ov_hi"] = agree_hi / max(1, n_hi)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--override-weight", type=float, default=2.0)
    ap.add_argument("--kl-coef", type=float, default=0.5)
    ap.add_argument("--v-coef", type=float, default=0.5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--v-outcome-coef", type=float, default=0.0,
                    help="> 0: also regress the value head to the fight outcome (+1 won / -1 lost)")
    ap.add_argument("--min-gap", type=float, default=0.0,
                    help="overrides whose search value gap (chosen - prior top) is below this keep the prior action as target")
    ap.add_argument("--soft-tau", type=float, default=0.0,
                    help="> 0: target = softmax(search value / tau) over the root candidates (searched decisions only)")
    ap.add_argument("--boltzmann-tau", type=float, default=0.0,
                    help="> 0: target proportional to p_old(c) * exp(cand_val(c) / tau) over root candidates (MPO-style)")
    ap.add_argument("--gap-weight", type=float, default=0.0,
                    help="> 0: multiply loss weight by (1 + gap_weight * max(0, chosen_val - prior_top_val))")
    ap.add_argument("--cosine", action="store_true", help="cosine LR decay to 5% of lr over epochs")
    ap.add_argument("--init", type=Path, default=INIT)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(4)

    obs, meta = load_shards(args.data)
    cases = np.unique(meta["case"])
    val_cases = set(rng.choice(cases, size=max(1, len(cases) // 10), replace=False).tolist())
    is_val = np.array([c in val_cases for c in meta["case"]])
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)

    model, ckpt = load_7c_combat_checkpoint(args.init)
    old = copy.deepcopy(model).eval()
    old_logits, old_vals = _old_outputs(old, obs)
    override = meta["searched"] & (meta["target"] != meta["prior_top"])
    gap = np.zeros(len(override), np.float32)
    for i in np.flatnonzero(override):
        ci = list(meta["cand_idx"][i])
        if meta["target"][i] in ci and meta["prior_top"][i] in ci:
            gap[i] = max(0.0, meta["cand_val"][i][ci.index(meta["target"][i])] - meta["cand_val"][i][ci.index(meta["prior_top"][i])])
    if args.min_gap > 0:
        weak = override & (gap < args.min_gap)
        meta["target"] = np.where(weak, meta["prior_top"], meta["target"])
        override = override & ~weak
        print(f"min_gap={args.min_gap}: kept {int(override.sum())} overrides, reverted {int(weak.sum())}", flush=True)
    w_all = np.where(override, args.override_weight, 1.0).astype(np.float32)
    tgt_all = torch.from_numpy(meta["target"].astype(np.int64))
    y_out = torch.from_numpy(np.where(meta["won"], 1.0, -1.0).astype(np.float32))
    n_slots = obs["action_mask"].shape[1]
    soft = None
    if args.soft_tau > 0 or args.boltzmann_tau > 0:
        # Soft / Boltzmann search targets: small value gaps stay smooth instead of forcing coin-flip one-hots.
        old_p_np = F.softmax(old_logits, -1).numpy()
        old_logp_np = F.log_softmax(old_logits, -1).numpy()
        soft = old_p_np.copy()
        tau = args.boltzmann_tau if args.boltzmann_tau > 0 else args.soft_tau
        use_prior = args.boltzmann_tau > 0
        for i in np.flatnonzero(meta["searched"]):
            ci = meta["cand_idx"][i]
            k = int((ci >= 0).sum())
            if k >= 2:
                c = ci[:k]
                z = meta["cand_val"][i][:k] / tau
                if use_prior:
                    z = z + np.maximum(old_logp_np[i, c], -20.0)
                z = np.exp(z - z.max())
                soft[i] = 0.0
                soft[i, c] = z / z.sum()
        soft = torch.from_numpy(soft)
        w_all = np.ones(len(tgt_all), np.float32)
    if args.gap_weight > 0:
        w_all = w_all * (1.0 + args.gap_weight * gap)
    w_all = torch.from_numpy(w_all)

    out_dir = OUT_ROOT / f"distill{args.tag}_seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_path.write_text("")

    def log(rec):
        print(json.dumps(rec), flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    log({"epoch": 0, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "overrides_train": int(override[tr_idx].sum()),
         **_val_metrics(model, obs, meta, va_idx, gap=gap)})
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05) if args.cosine else None
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        tot = {"ce": 0.0, "kl": 0.0, "v": 0.0, "n": 0}
        for s in range(0, len(perm), args.batch):
            b = perm[s : s + args.batch]
            lg, v = model(*_batch(obs, b))
            logp = F.log_softmax(lg, -1)
            if soft is not None:
                ce = (-(soft[b] * logp.clamp_min(-1e4)).sum(-1) * w_all[b]).mean()
            else:
                ce = (F.nll_loss(logp, tgt_all[b], reduction="none") * w_all[b]).mean()
            old_p = F.softmax(old_logits[b], -1)
            kl = (old_p * (F.log_softmax(old_logits[b], -1) - logp)).sum(-1).mean()
            vl = ((v - old_vals[b]) ** 2).mean()
            loss = ce + args.kl_coef * kl + args.v_coef * vl
            if args.v_outcome_coef > 0:
                loss = loss + args.v_outcome_coef * ((v - y_out[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            tot["ce"] += float(ce.detach()) * len(b)
            tot["kl"] += float(kl.detach()) * len(b)
            tot["v"] += float(vl.detach()) * len(b)
            tot["n"] += len(b)
        if sched is not None:
            sched.step()
        model.eval()
        log({"epoch": ep, "ce": tot["ce"] / tot["n"], "kl_old": tot["kl"] / tot["n"], "v_drift": tot["v"] / tot["n"],
             "sec": round(time.perf_counter() - t0, 1), **_val_metrics(model, obs, meta, va_idx, gap=gap)})
    torch.save({**{k: v for k, v in ckpt.items() if k != "model_state_dict"}, "model_state_dict": model.state_dict(),
                "config": {**ckpt.get("config", {}), "stage": "it09-search-distill", "distill_args": {k: str(v) for k, v in vars(args).items()}}},
               out_dir / "last.pt")
    print("saved", (out_dir / "last.pt").relative_to(ROOT))


if __name__ == "__main__":
    main()
