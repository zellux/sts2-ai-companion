"""Generate fixed seed splits (if missing) and run M1 baseline evaluations + replay verification."""
from __future__ import annotations

import json
from pathlib import Path

from .baselines import HeuristicPolicy, RandomLegalPolicy
from .encoder import CombatEncoder
from .eval import compare_paired, evaluate_policy, format_eval_line, save_json
from .protocol import ROOT, SEEDS_PATH, build_default_seeds, load_protocol, load_seeds
from .replay import replay_log


def main() -> None:
    protocol = load_protocol()
    if not SEEDS_PATH.exists():
        seeds = build_default_seeds(protocol)
        save_json(seeds, SEEDS_PATH)
        print(f"Wrote fixed seed splits to {SEEDS_PATH}")
    else:
        seeds = load_seeds(SEEDS_PATH)

    out_dir = ROOT / "experiments" / "m1_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder = CombatEncoder(protocol)
    print(f"Encoder tensor spec: {encoder.tensor_spec()}")

    policies = [RandomLegalPolicy(), HeuristicPolicy(encoder)]
    splits = ["sanity_small", "dev", "test", "unseen_encounters"]

    results = {}
    for split in splits:
        results[split] = {}
        for pol in policies:
            summary = evaluate_policy(pol, split, workers=8, seeds_data=seeds, protocol=protocol)
            results[split][pol.name] = summary
            print(format_eval_line(summary))
            save_json(summary.to_dict(), out_dir / f"{pol.name}_{split}.json")

        comp = compare_paired(
            results[split]["heuristic_lethal_defend"],
            results[split]["random_legal"],
        )
        save_json(comp, out_dir / f"paired_heuristic_vs_random_{split}.json")
        wd = comp["paired_win_rate_diff"]
        hd = comp["paired_hp_loss_diff_on_joint_wins"]
        print(
            f"  -> heuristic vs random ({split}): "
            f"Δwin={wd['mean']*100:+.1f}% [{wd['ci95_low']*100:+.1f}%, {wd['ci95_high']*100:+.1f}%] | "
            f"Δwin_hp_loss={hd['mean']:+.2f} [{hd['ci95_low']:+.2f}, {hd['ci95_high']:+.2f}] "
            f"(joint wins={comp['joint_wins_count']})"
        )

    # M1 acceptance check: deterministically replay a logged failure!
    heur_test = results["test"]["heuristic_lethal_defend"]
    if heur_test.sample_failures:
        replayed = replay_log(heur_test.sample_failures[0], verbose=False)
        print(f"Replay verification passed: {json.dumps(replayed)}")


if __name__ == "__main__":
    main()
