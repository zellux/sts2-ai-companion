"""Compare the same two searched actions on B's Act 1 removal screens across students."""
import argparse
import json

import numpy as np
import onnxruntime as ort

from ..protocol import ROOT
from ..stage4.protocol import MACRO_OBS_KEYS
from .it13_soft import distribution


def comparisons():
    data = ROOT / "experiments/it13_data/explore"
    obs = {k: [] for k in (*MACRO_OBS_KEYS, "cand", "q", "se", "probs", "choice", "pol")}
    indices, runs, ids = [], [], []
    offset = 0
    for path in sorted(data.glob("shard_*.npz")):
        with np.load(path) as shard:
            run = shard["run"] + offset
            offset = int(run.max()) + 1
            net = shard["net"].astype(bool)
            runs.extend(run[net])
            acts = shard["acts_json"]
            keep = []
            for i in np.flatnonzero(net & (shard["state_vec"][:, 0] == 0) & (shard["phase"] == 3)):
                kinds = [(a.get("card") or {}).get("kind") if a.get("purpose") == "remove" else None
                         for a in json.loads(acts[i])]
                if {"StrikeIronclad", "DefendIronclad"} <= set(kinds):
                    keep.append(i)
                    indices.append([kinds.index("StrikeIronclad"), kinds.index("DefendIronclad")])
                    ids.append(run[i])
            if keep:
                for k in obs:
                    obs[k].append(shard[k][keep])
    unique = np.unique(runs)
    val = np.random.default_rng(0).choice(unique, len(unique) // 10, replace=False)
    return {k: np.concatenate(v) for k, v in obs.items()}, np.array(indices), np.isin(ids, val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kl", action="store_true")
    args = parser.parse_args()
    arms = ("kl_f", "kl_g", "kl_h") if args.kl else ("soft_c", "soft_d", "soft_e")
    root = ROOT / "experiments/it13_macro"
    data, cols, val = comparisons()
    rows = np.arange(len(cols))[:, None]
    actions = data["cand"][rows, cols]
    q = data["q"][rows, cols]
    inputs = {k: v.astype(np.float32) if v.dtype == np.float16 else v
              for k, v in data.items() if k in MACRO_OBS_KEYS}
    # On removal screens CE and KL share the same action mask. Their combined
    # optimum for a free per-state distribution is proportional to w*t + beta*p.
    # Identical action encodings must also share a logit, so average within each set.
    from .it11_distill import batch
    from .it12_potions import warm_start
    from ..stage5.model import MacroCandidateActorCritic
    import torch

    ck = warm_start(torch.load(ROOT / "experiments/it11_macro/distill_v5_r5/last.pt",
                               weights_only=False, map_location="cpu"))
    teacher = MacroCandidateActorCritic(ck["spec"], state_hidden=ck["config"]["state_hidden"],
                                        cand_hidden=ck["config"]["cand_hidden"])
    teacher.load_state_dict(ck["model_state_dict"])
    with torch.no_grad():
        prior = teacher.eval().forward_dict(batch(data, slice(None)))[0].softmax(-1).numpy()
    same = np.repeat(data["action_mask"][:, None, :], 2, axis=1)
    for key in ("action_card_ids", "action_relic_ids", "action_potion_ids", "action_feats"):
        v = data[key].reshape(len(cols), prior.shape[1], -1)
        same &= (v[:, None, :, :] == v[rows, actions][:, :, None, :]).all(-1)

    def preferred(dist):
        average = (dist[:, None, :] * same).sum(2) / same.sum(2)
        return average[:, 1] > average[:, 0]

    report = {}
    for name in ("explore", *arms):
        path = root / name / "pkg"
        cfg = json.loads((path / "manifest.json").read_text())["training_config"]
        if "tau" not in cfg:
            target = np.zeros_like(prior)
            target[rows[:, 0], data["choice"]] = 1
        else:
            target = distribution(data, cfg["tau"], cfg["alpha"], cfg["adaptive"])
        weight = np.where(data["choice"] != data["pol"], cfg["override_w"], 1)
        combined = weight[:, None] * target + cfg["beta"] * prior
        raw_pref, combined_pref = preferred(target), preferred(combined)
        session = ort.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])
        logits, = session.run(["logits"], inputs)
        pair = logits[rows, actions]
        diff = pair[:, 1] - pair[:, 0]
        report[name] = {}
        for split, mask in (("train", ~val), ("val", val)):
            report[name][split] = dict(n=int(mask.sum()), defend_q_higher=int((q[mask, 1] > q[mask, 0]).sum()),
                                       mean_defend_target=float(target[mask, actions[mask, 1]].mean()),
                                       target_prefers_defend=int(raw_pref[mask].sum()),
                                       with_kl_prefers_defend=int(combined_pref[mask].sum()),
                                       defend_ranked_above_strike=int((diff[mask] > 0).sum()),
                                       mean_pair_defend_probability=float((1 / (1 + np.exp(-diff[mask]))).mean()))
    filename = "kl_removal_pairs.json" if args.kl else "removal_pairs.json"
    (root / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
