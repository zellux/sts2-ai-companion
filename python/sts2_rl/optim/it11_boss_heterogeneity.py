"""Iteration 11: does the value of a card / relic depend on which Boss you are about to fight?

Uses the It-10 combo data (random deck / relic edits applied at real Act 2 / Act 3 Boss starts, 4 fights per
variant). For every Boss separately, fits a binomial logit model of the fight result on the edit (cards added by
kind x upgraded, relics added, basic / non-basic removals, smiths, relic removals) with one fixed effect per real
start, so item effects are within-start and on the logit scale (base rates differ a lot between Bosses: an equal
logit effect means very different probability effects at 10% and 80%). Standard errors from a cluster (start)
bootstrap. Per item, Cochran's Q across the 3 Bosses of the act tests heterogeneity (BH-corrected).

Also reports how well one Boss's item ranking predicts another's (correlation of effects across Bosses vs the
split-half reliability within a Boss), i.e. whether Boss-specific preparation could change decisions.

  PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it11_boss_heterogeneity --out experiments/it11_diag/boss_heterogeneity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import chi2

from .it10_combo_model import load

ACTS = {"act2": ("KAISER_CRAB_BOSS", "THE_INSATIABLE_BOSS", "KNOWLEDGE_DEMON_BOSS"),
        "act3": ("TEST_SUBJECT_BOSS", "QUEEN_BOSS", "AEONGLASS_BOSS")}
MIN_N = 300  # per Boss: an item must be added at least this often to be tested


def design(rows, starts, names):
    I, J, V, k, n, sid = [], [], [], [], [], []

    def col(nm):
        return names.setdefault(nm, len(names))

    for i, r in enumerate(rows):
        e, c = r["e"], starts[r["sid"]]
        for kd, u in e["add"]:
            I.append(i); J.append(col(f'+card:{kd}{"+" if u else ""}')); V.append(1.0)
        for x in e["radd"]:
            I.append(i); J.append(col(f"+relic:{x}")); V.append(1.0)
        for j in e["rm"]:
            kd = c["deck"][j]["kind"]
            I.append(i); J.append(col("-basic" if kd in ("StrikeIronclad", "DefendIronclad") else "-nonbasic")); V.append(1.0)
        if e["smith"]:
            I.append(i); J.append(col("smith")); V.append(float(len(e["smith"])))
        for _ in e["rrm"]:
            I.append(i); J.append(col("-relic")); V.append(1.0)
        k.append(sum(r["wins"])); n.append(len(r["wins"])); sid.append(r["sid"])
    return I, J, V, np.array(k, float), np.array(n, float), np.array(sid)


def fit(X, k, n, s_idx, n_starts, l2=1e-3, iters=200):
    """Binomial logit with start fixed effects; returns item coefficients."""
    Xt = torch.from_numpy(X)
    kt, nt, st = torch.from_numpy(k), torch.from_numpy(n), torch.from_numpy(s_idx)
    beta = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    alpha = torch.zeros(n_starts, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([beta, alpha], lr=1, max_iter=iters, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ beta + alpha[st]
        nll = (nt * torch.nn.functional.softplus(z) - kt * z).sum() / nt.sum()
        loss = nll + l2 * (beta ** 2).sum() + 1e-4 * (alpha ** 2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return beta.detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("experiments/it10_data/combo_act23"))
    ap.add_argument("--boot", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    D = load(args.data)
    rows, starts = D["rows"], D["starts"]
    rng = np.random.default_rng(0)
    rep = {}
    for act, bosses in ACTS.items():
        names: dict[str, int] = {}
        per = {}
        for b in bosses:
            sel = [r for r in rows if starts[r["sid"]]["encounter"] == b]
            per[b] = design(sel, starts, names)
        P = len(names)
        inv_names = {v: k for k, v in names.items()}
        est, se, cnt, base, halves = {}, {}, {}, {}, {}
        for b in bosses:
            I, J, V, k, n, sid = per[b]
            X = sp.csr_matrix((V, (I, J)), shape=(len(k), P)).toarray()
            u, s_idx = np.unique(sid, return_inverse=True)
            cnt[b] = (X > 0).sum(0)
            base[b] = float(k.sum() / n.sum())
            est[b] = fit(X, k, n, s_idx, len(u))
            # cluster bootstrap over starts
            members = [np.where(s_idx == i)[0] for i in range(len(u))]
            boots = []
            for _ in range(args.boot):
                pick = rng.integers(0, len(u), len(u))
                idx = np.concatenate([members[i] for i in pick])
                new_s = np.concatenate([np.full(len(members[i]), j) for j, i in enumerate(pick)])
                boots.append(fit(X[idx], k[idx], n[idx], new_s, len(pick), iters=100))
            se[b] = np.std(boots, axis=0, ddof=1)
            # split-half reliability: two disjoint halves of the starts
            perm = rng.permutation(len(u))
            hs = []
            for half in (perm[: len(u) // 2], perm[len(u) // 2:]):
                idx = np.concatenate([members[i] for i in half])
                new_s = np.concatenate([np.full(len(members[i]), j) for j, i in enumerate(half)])
                hs.append(fit(X[idx], k[idx], n[idx], new_s, len(half)))
            halves[b] = hs
            print(f"{act} {b}: base {base[b]:.3f}, variants {len(k)}, starts {len(u)}", flush=True)

        items = [j for j in range(P) if all(cnt[b][j] >= MIN_N for b in bosses)]
        tab = []
        for j in items:
            bb = np.array([est[b][j] for b in bosses])
            ss = np.array([se[b][j] for b in bosses])
            w = 1 / ss ** 2
            m = (w * bb).sum() / w.sum()
            Q = float((w * (bb - m) ** 2).sum())
            tab.append({"item": inv_names[j], "logit": dict(zip(bosses, bb.round(3).tolist())),
                        "se": dict(zip(bosses, ss.round(3).tolist())), "pooled": round(float(m), 3),
                        "Q": round(Q, 2), "p": float(chi2.sf(Q, len(bosses) - 1)),
                        "spread": round(float(bb.max() - bb.min()), 3)})
        # Benjamini-Hochberg
        ps = np.array([t["p"] for t in tab])
        order = np.argsort(ps)
        q = np.empty(len(ps))
        q[order] = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
        for t, qq in zip(tab, q):
            t["q_bh"] = float(min(qq, 1.0))
        tab.sort(key=lambda t: t["p"])
        Qsum = float(sum(t["Q"] for t in tab))
        dfsum = (len(bosses) - 1) * len(tab)

        # ranking agreement across Bosses vs within-Boss reliability (items common to all)
        idx = np.array(items)
        cross = {}
        for a in range(len(bosses)):
            for c in range(a + 1, len(bosses)):
                cross[f"{bosses[a]}~{bosses[c]}"] = float(np.corrcoef(est[bosses[a]][idx], est[bosses[c]][idx])[0, 1])
        within = {b: float(np.corrcoef(halves[b][0][idx], halves[b][1][idx])[0, 1]) for b in bosses}
        # Spearman-Brown full-sample reliability; disattenuated cross-Boss correlation
        rel = {b: 2 * r / (1 + r) for b, r in within.items()}
        disatt = {}
        for key, r in cross.items():
            a, c = key.split("~")
            disatt[key] = float(r / np.sqrt(max(rel[a], 1e-6) * max(rel[c], 1e-6)))
        rep[act] = {"bosses": list(bosses), "base_win": base, "n_items_tested": len(tab),
                    "global_Q": Qsum, "global_df": dfsum, "global_p": float(chi2.sf(Qsum, dfsum)),
                    "n_sig_bh05": int(sum(t["q_bh"] < 0.05 for t in tab)),
                    "cross_boss_corr": cross, "split_half_corr": within, "reliability": rel,
                    "disattenuated_cross_corr": disatt, "items": tab}
        print(f"{act}: items {len(tab)}, global Q {Qsum:.1f} on {dfsum} df (p={chi2.sf(Qsum, dfsum):.2g}), "
              f"BH<0.05: {rep[act]['n_sig_bh05']}", flush=True)
        print("  cross-Boss corr", {k: round(v, 3) for k, v in cross.items()}, flush=True)
        print("  reliability", {k: round(v, 3) for k, v in rel.items()}, "disattenuated",
              {k: round(v, 3) for k, v in disatt.items()}, flush=True)
        for t in tab[:12]:
            print(f"  {t['item']:32s} p={t['p']:.1e} q={t['q_bh']:.3f} " +
                  " ".join(f"{b.split('_')[0][:6]}={t['logit'][b]:+.2f}±{1.96 * t['se'][b]:.2f}" for b in bosses), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
