# Iteration 13 · Weak encounter pools and exploration

## Questions

1. Does correcting the order of weak and regular encounters during search improve the distilled policy?
2. At the same search budget, does broader exploration expose better alternatives and improve the student?

## Controls

Use Ironclad A0, It-09 combat with potion conservation, It-11 round 5 macro weights, It-11 V1, swaps enabled, and the It-12 training and evaluation seed panels. The original student is `experiments/it12_macro/r1/pkg`. Keep the four-epoch distillation recipe, value function, horizon of four floors, 12 worlds, and override thresholds fixed. The original arm predates bridge fix `53597a3`.

The fixed arm repeats the It-12 collection with that fix. The exploration arm replays its actual trajectories and verifies the baseline observations, candidates, actions of the incumbent, and run outcomes. It recomputes search labels on saved states. A changed label never changes which state gets visited next during collection. Run outcomes in both datasets therefore belong to the fixed trajectory. The final evaluation plays the students independently.

## Exploration

Keep the incumbent. Group card selections by visible attributes except the instance index. Sample a representative within each group. For each remaining slot choose uniformly over remaining groups with probability 0.5, otherwise sample proportionally to their highest individual prior. Retain the original potion comparisons, heuristic screens and forced choices. The bridge does not expose every per-instance attribute, so group membership does not guarantee identical outcomes.

Use spare slots from duplicate removal to evaluate skipped high-confidence screens. Sample further eligible screens with probability 0.10 while two third slots can fund each additional comparison. Refill residual slots if needed to preserve the per-run budget. This matches candidate-world counts, not wall time or the number of labels. No card receives a special preference.

## Measurements

Collect 3,000 S12SA starts in 140 shards. Compare wins on 6,000 paired S12DEV seeds with swaps enabled. Report fixed minus original, exploration minus fixed, and exploration minus original with paired bootstrap intervals. Count 6,000-step timeouts as losses and list those seeds. Also record candidate coverage, overrides and Act 1 removals. These are development comparisons on reused seeds. A new panel would be needed for independent confirmation.

## Reproduction

Run from the repository root after building the release bridge.

```sh
export PYTHONPATH=python
py=.venv/bin/python
data=experiments/it13_data
models=experiments/it13_macro
"$py" -m sts2_rl.optim.it12_search_data --n 3000 --shards 140 --workers 14 --out "$data/fixed"
"$py" -m sts2_rl.optim.it12_distill --data "$data/fixed" --epochs 4 --out "$models/fixed"
"$py" -m sts2_rl.optim.it12_eval --package "$models/fixed/pkg" --n 6000 --out "$models/fixed/dev6000.json"
"$py" -m sts2_rl.optim.it13_explore --source "$data/fixed" --out "$data/explore"
"$py" -m sts2_rl.optim.it13_check --source "$data/fixed" --out "$data/explore"
"$py" -m sts2_rl.optim.it12_distill --data "$data/explore" --epochs 4 --out "$models/explore"
"$py" -m sts2_rl.optim.it13_eval --fixed "$models/fixed/pkg" --explore "$models/explore/pkg" --out "$models/paired6000.json"
```

Both new packages retain the It-12 architecture and protocol. The compatibility report in `fixed/dev6000.json` uses the legacy field names `it12_off` and `it12_on` for the fixed student. Use `paired6000.json` for direct arm comparisons.
