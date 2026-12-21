"""Aggregate Burning Pact counterfactual windows. Prints a summary and writes summary.json."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import os
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("BPCF_OUT", ROOT / "target/burning_pact_cf"))


def load():
    recs = []
    for f in sorted((OUT / "windows").glob("*.json.gz")):
        recs.append(json.load(gzip.open(f, "rt")))
    return recs


def boot(diffs, groups, n=5000, seed=0):
    """Percentile CI of the mean difference, resampling source runs (cluster bootstrap)."""
    rng = random.Random(seed)
    keys = sorted(groups)
    vals = []
    for _ in range(n):
        tot = cnt = 0
        for _ in keys:
            k = rng.choice(keys)
            for d in groups[k]:
                tot += d
                cnt += 1
        vals.append(tot / max(1, cnt))
    vals.sort()
    return vals[int(.025 * n)], vals[int(.975 * n)]


def main():
    recs = load()
    S = dict(sources=len(recs), runs_end=Counter(r["run_end"] for r in recs),
             checked=sum(r.get("checked") or 0 for r in recs), seconds=sum(r["seconds"] for r in recs))
    ents = [(r, e) for r in recs for e in r["entries"]]
    S["entries"] = len(ents)
    S["entry_status"] = Counter(e["status"] for _, e in ents)
    wins = [(r, e, e["window"]) for r, e in ents if e.get("status") == "window"]
    S["windows"] = len(wins)
    S["not_restored"] = sum(not w.get("restored") for _, _, w in wins)
    wins = [x for x in wins if x[2].get("restored")]
    S["by_split"] = Counter(r["split"] for r, _, _ in wins)
    S["by_room"] = Counter(w["room"] for _, _, w in wins)
    S["by_act"] = Counter(e["act"] for _, e, _ in wins)
    # F8 usage at the window and later on the true-RNG B path.
    S["f8_greedy_plays_bp_at_window"] = sum(w["greedy_is_bp"] for _, _, w in wins)
    pb = sorted(w["p_bp"] for _, _, w in wins)
    S["p_bp_quantiles"] = [round(pb[int(q * (len(pb) - 1))], 6) for q in (.1, .5, .9, .99)]
    S["b_true_bp_played"] = sum(bool(e["b_true"].get("bp_played")) for _, e, _ in wins)
    S["b_true_targets"] = Counter(e["b_true"].get("bp_target") for _, e, _ in wins if e["b_true"].get("bp_target"))
    S["eval_b_any_bp_played"] = sum(w["eval_b"]["bp_played"] > 0 for _, _, w in wins)
    # A (original deck) vs B (injected, true RNG): single draws, descriptive only.
    ab = [(e["a_win"], e["b_true"]["win"], e.get("a_hp"), e["b_true"].get("hp")) for _, e, _ in wins
          if e.get("a_win") is not None and e["b_true"].get("win") is not None]
    S["A_vs_B_true"] = dict(n=len(ab), a_wins=sum(a for a, *_ in ab), b_wins=sum(b for _, b, *_ in ab),
                            mean_hp_a=sum(x[2] for x in ab) / max(1, len(ab)),
                            mean_hp_b=sum(x[3] for x in ab) / max(1, len(ab)))
    # Screening and verification.
    scr = Counter()
    verified = []
    for r, e, w in wins:
        if "screen_winner" in w:
            scr["screen_better"] += 1
            v = w["verify"]
            verified.append((r, e, w, v))
            scr["win_label"] += v["win_label"]
            scr["hp_label"] += v["hp_label"]
            scr["verify_gained"] += v["gained"]
            scr["verify_lost"] += v["lost"]
    S["screen"] = scr
    S["screen_ties_all_equal"] = sum(len({(s["wins"], round(s["hp"], 3), s["potions"]) for s in w["screen"].values()}) == 1
                                     for _, _, w in wins)
    S["orig_screen_losses"] = sum(w["screen"]["orig"]["wins"] < w["screen"]["orig"]["valid"] for _, _, w in wins)
    S["any_cand_flip_in_screen"] = sum(max(s["wins"] for s in w["screen"].values()) > min(s["wins"] for s in w["screen"].values())
                                       for _, _, w in wins)
    labels = [(r, e, w) for r, e, w in wins if w["decision"] != "orig"]
    S["labels"] = len(labels)
    S["labels_by_split"] = Counter(r["split"] for r, _, _ in labels)
    S["labels_by_room"] = Counter(w["room"] for _, _, w in labels)
    S["label_kind"] = Counter("win" if w["verify"]["win_label"] else "hp" for _, _, w in labels)
    S["label_targets"] = Counter(w["decision"] for _, _, w in labels)
    S["label_orig_action"] = Counter("bp-other-target" if w["greedy_is_bp"] else "not-bp" for _, _, w in labels)
    # Screen winner target distribution vs F8's own pick probability at the prompt.
    tgt_rank = []
    for _, _, w in labels:
        pp = w.get("pick_probs") or {}
        t = w["decision"].split(":", 1)[1]
        if pp:
            tgt_rank.append(sorted(pp, key=pp.get, reverse=True).index(t))
    S["label_target_rank_in_f8_pick_probs"] = Counter(tgt_rank)
    # Evaluation C vs B on unseen worlds, all windows (C == B where no label).
    out = {}
    for split in ("train", "dev", "holdout", "all"):
        groups = defaultdict(list)
        hp_groups = defaultdict(list)
        g = l = n = 0
        for r, e, w in wins:
            if split != "all" and r["split"] != split:
                continue
            b = w["eval_b_raw"]
            c = w.get("eval_c_raw", b)
            for (bw, bh, _), (cw, ch, _) in zip(b, c):
                if bw is None or cw is None:
                    continue
                d = int(bool(cw)) - int(bool(bw))
                groups[r["seed"]].append(d)
                n += 1
                g += d > 0
                l += d < 0
                if bw and cw:
                    hp_groups[r["seed"]].append(ch - bh)
        mean = sum(sum(v) for v in groups.values()) / max(1, n)
        hp = sum(sum(v) for v in hp_groups.values()) / max(1, sum(len(v) for v in hp_groups.values()))
        out[split] = dict(pairs=n, gained=g, lost=l, win_pp=100 * mean,
                          win_ci=[100 * x for x in boot([], groups)] if groups else None,
                          hp_both_win=hp, hp_ci=list(boot([], hp_groups)) if hp_groups else None,
                          b_win_rate=None)
    S["eval_C_minus_B"] = out
    # Restricted to labelled windows only.
    lab = {}
    for split in ("train", "dev", "holdout", "all"):
        rows = [w["eval_cmp"] for r, e, w in labels if split == "all" or r["split"] == split]
        lab[split] = dict(windows=len(rows), gained=sum(x["gained"] for x in rows), lost=sum(x["lost"] for x in rows),
                          hp_gain_mean=sum(x["hp_gain"] for x in rows) / max(1, len(rows)))
    S["eval_labelled_only"] = lab
    S["cost"] = dict(seconds_per_source=S["seconds"] / max(1, len(recs)))
    print(json.dumps(S, indent=1, default=str))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
