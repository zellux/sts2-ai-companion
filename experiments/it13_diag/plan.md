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

## Soft-target follow-up

Reuse B's 159,921 training decisions and 17,603 validation decisions. Keep four epochs, seed 0, the It-11 round 5 initialization, KL coefficient 1 and CE weights of 3 on search overrides and 1 elsewhere. All arms normalize the student over legal actions. Only searched candidates receive target mass. This can penalize unsearched actions, including other copies of a searched card.

- C uses softmax of Q divided by 0.005. The median top-two gap is 0.00424.
- D adds 0.1 times the log of the logged candidate prior floored at 1e-6 to C's scores before softmax. This is an extra weak prior on top of the same KL anchor.
- E replaces C's temperature with the square root of 0.005 squared plus twice the mean of squared candidate standard errors on that screen. This proxy omits covariance between estimates from the same simulated worlds.

For the removal diagnostic, use the first searched Strike and Defend per Act 1 removal screen containing both, just as in the initial audit. Report training and validation separately. Normalize the two selected logits alone to measure relative preference. With CE target t, weight w, teacher distribution p and KL coefficient beta, the per-screen optimum is proportional to w t + beta p. Average the mass per action within identical encodings, since copies with identical inputs must share logits. The actual model shares parameters across screens and may disagree with this optimum. A higher search value does not establish a causal advantage.

The primary comparison is each student against B on the same 6,000 S12DEV seeds. Also replay It-12. Bootstrap intervals are paired by seed and unadjusted for multiple comparisons. This is a reused development set and a single training seed.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
models=experiments/it13_macro
for arm in c d e; do
  "$py" -m sts2_rl.optim.it13_soft "$arm" --data experiments/it13_data/explore --out "$models/soft_$arm" --init experiments/it11_macro/distill_v5_r5/last.pt
done
"$py" -m sts2_rl.optim.it13_removal
"$py" -m sts2_rl.optim.it13_eval --explore "$models/explore/pkg" --soft "$models/soft_c/pkg" "$models/soft_d/pkg" "$models/soft_e/pkg" --out "$models/soft6000.json"
```

## Hard-label KL ablation

Use the same hard labels and initialization as B. Set the KL coefficient to 0.3 for F, 0.1 for G and 0 for H. This tests the effect of the training penalty. Every arm still inherits the old weights, search candidate selection and the threshold for replacing a prior choice. Even H retains these sources of bias.

Use paired win rate against B as the primary outcome. Repeat the It-12 control and check both baselines against the previous evaluation. Count timeouts as losses. The paired bootstrap intervals are nominal 95% intervals on the reused development seeds with one training seed. For each screen type, compare raw ONNX first choices against the hard labels and B on the same 17,603 validation decisions. Agreement measures imitation, which can diverge from win rate. The removal diagnostic uses the same two searched actions as in the soft-target experiment.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
models=experiments/it13_macro
for spec in f:0.3 g:0.1 h:0; do
  "$py" -m sts2_rl.optim.it12_distill --data experiments/it13_data/explore --out "$models/kl_${spec%:*}" --init experiments/it11_macro/distill_v5_r5/last.pt --beta "${spec#*:}"
done
"$py" -m sts2_rl.optim.it13_removal --kl
"$py" -m sts2_rl.optim.it13_kl
"$py" -m sts2_rl.optim.it13_eval --explore "$models/explore/pkg" --kl "$models/kl_f/pkg" "$models/kl_g/pkg" "$models/kl_h/pkg" --out "$models/kl6000.json"
```
