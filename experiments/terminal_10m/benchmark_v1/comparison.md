# Six-checkpoint comparison on Benchmark V1

F8 R52 had the highest full-run win rate at 53.86%. Its gain over F6 R210 was 8.02 percentage points (paired 95% interval +5.46 to +10.52). Against F7 R363 the estimate was +2.00 points (−0.45 to +4.51). The latter remains uncertain. F8 R20 to R52 moved by +0.65 points (−1.75 to +3.06). Keep R52 as a candidate for fresh confirmation.

## A · Full games

All models attempted 2,000 seeds. The first four models each had one timeout on a different seed. The table uses the same 1,996 completed seeds throughout. Boss conversion divides victories by final boss arrivals within each policy.

| Checkpoint | Act 1 cleared | Act 2 cleared | Final boss reached | Victories | Win rate | Boss conversion |
|---|---:|---:|---:|---:|---:|---:|
| F6-087 | 1923 | 1724 | 1671 | 925 | 46.34% | 55.36% |
| F6-210 | 1941 | 1773 | 1701 | 915 | 45.84% | 53.79% |
| F7-180 | 1934 | 1738 | 1692 | 961 | 48.15% | 56.80% |
| F7-363 | 1943 | 1759 | 1718 | 1035 | 51.85% | 60.24% |
| F8-020 | 1950 | 1776 | 1709 | 1062 | 53.21% | 62.14% |
| F8-052 | 1951 | 1790 | 1721 | 1075 | 53.86% | 62.46% |

F8 R52 won 409 seeds that F6 R210 lost and lost 249 that F6 won. Relative to F7 R363 the counts were 345 and 305. F8 R52 reached the final boss only three more times than F7 R363 yet recorded 40 more victories. Each policy takes its own deck, HP, relics and potions into those fights. A higher conversion rate alone cannot separate resource preparation from execution.

## B and C · Mechanics and tactical solutions

Only 178 of the 580 paired mechanics cases have binary criteria. The other 402 measure preference shifts. Their per-probe probability changes are in the JSON. Tactical scores count complete solutions except for the opener column.

| Checkpoint | Mechanics /178 | Opener /2000 | Solved /2000 | Lethal /400 | Survive /300 | Combo /400 | Balance /300 | Targets /200 | Pen Nib /200 | Cycle /200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F6-087 | 121 | 1338 | 843 | 185 | 264 | 148 | 67 | 107 | 72 | 0 |
| F6-210 | 121 | 1294 | 826 | 187 | 269 | 127 | 66 | 100 | 77 | 0 |
| F7-180 | 121 | 1333 | 872 | 214 | 251 | 136 | 79 | 114 | 78 | 0 |
| F7-363 | 119 | 1300 | 801 | 160 | 270 | 146 | 62 | 102 | 61 | 0 |
| F8-020 | 118 | 1325 | 834 | 167 | 263 | 164 | 64 | 109 | 67 | 0 |
| F8-052 | 122 | 1351 | 846 | 171 | 271 | 168 | 53 | 117 | 66 | 0 |

F7 R180 solved the most puzzles but ranked below both F8 checkpoints in full games. F8 R52 solved 45 more than F7 R363 (+2.25 points, interval +1.15 to +3.40). Four-play lethal combinations improved by 22, while maximum safe damage lost nine. All six failed the narrow retrieval-then-draw family. This supports a targeted diagnostic on fresh examples. The suite itself stays held out.

## D–F · Matched starts, macro choices and value estimates

| Checkpoint | Fights won /2000 | Final boss wins /450 | Mean HP cost | Pair act clear | Free move in pair | Critic MSE | Mean prediction |
|---|---:|---:|---:|---:|---:|---:|---:|
| F6-087 | 1766 | 248 | 33.12 | 85.588% | 86.65% | 0.01975 | 0.2078 |
| F6-210 | 1772 | 256 | 32.85 | 85.544% | 84.50% | 0.02451 | 0.1845 |
| F7-180 | 1770 | 255 | 32.81 | 85.719% | 83.00% | 0.02222 | 0.2059 |
| F7-363 | 1778 | 264 | 31.18 | 85.644% | 82.15% | 0.02339 | 0.2102 |
| F8-020 | 1776 | 258 | 32.44 | 85.581% | 83.05% | 0.02247 | 0.2264 |
| F8-052 | 1778 | 261 | 31.19 | 85.694% | 83.55% | 0.02159 | 0.2353 |

- **D.** F8 R52 and F7 R363 tied on survival. R52 saved 1.66 HP per start versus F6 R210 (interval 1.21 to 2.14), and spent 0.01 more than F7 R363 (−0.42 to +0.46). On fixed final boss entries R52 won three fewer than R363. A useful follow-up is to cross the policy that reaches the boss with the policy that plays the fight on fresh seeds.
- **E.** Between F7 R363 and F8 R52 the unconstrained greedy move changed on 221 roots. Pair preference changed on 139. Expected act clears under the frozen continuation changed by +0.05 percentage points (−0.08 to +0.18). Only five individual pairs met the original nominal screening threshold. Treat these as aggregate diagnostics. The restricted pairs omit some policies' preferred moves.
- **F.** The reference discounted target averaged 0.2371 across 1,000 roots. F8 R52 was closest in mean prediction. Its mean squared error change from F7 R363 was −0.00180 (−0.00479 to +0.00105). Fresh on-policy rollouts would be needed to claim improved calibration.

The full-run and replay jobs logged 5,849,180 checks with zero input errors. Counts include prefix replay and repeated observations.

## Scope and replication

This comparison uses the same local [Benchmark V1](README.md) artifacts for all six policies. The two cohorts reflect scheduling only. The initial cohort used F6 R87 (historical reference), F6 R210 (F7 parent) and F7 R363 (F8 parent). The second added F7 R180 (midpoint), F8 R20 (early) and F8 R52 (latest complete at sampling). Selection used checkpoint availability and training stage. F8 training continued independently on the 4090.

All policies use FP32 greedy CPU inference without search on the Mac Studio. All six use the same simulator per panel. Each full-game job starts eight seeds in parallel and shrinks the inference batch as episodes finish. Each candidate gets the same seed grouping. The game limit is 2,500 decisions. Exclude timeouts from individual denominators and use the six-way intersection for paired full-game comparisons. The paired 95% intervals resample source seeds with replacement 5,000 times, or puzzles for C. These are pointwise intervals for this suite, without a correction for comparing multiple checkpoints.

The v3 runtime provides visible event offers for F7 and F8. F6 weights use the legacy-to-v2 migration. The compiled registries and v3 vocabulary hash were checked before rollout. All 5,000 D–F roots were reconstructed for each cohort from the original prefixes. The comparison allows regenerated action previews and visible offer fields only. All 2,000 combat roots matched exactly. The new observations differed for 200 macro and 46 critic roots. The original tactical simulator and grader supplied C. Synthetic B and C use fixture encoders without the live-run guard. F6 R87 reproduced the original B greedy metrics and C family counts.

D counts a fight as survived upon reaching rewards. Net HP cost includes defeats at zero HP, healing and self-damage. These starts follow the F6 R87 distribution with deliberate boss oversampling. E restricts each actor to the original two actions. Score the preferred action on the eight existing futures with F6 R87 continuation. F compares the fifth head with the mean of eight frozen continuations per root. For a victory in T actions use 0.996 raised to T minus one, otherwise zero. All six checkpoints use that discount. F6 R87 generated the futures and has a home-policy advantage on this diagnostic. Neither E nor F estimates performance under each candidate's own continuation policy.

### Reproduce locally

Use a clean target/compare363 staging directory with the python, contracts, src, Cargo.toml and Cargo.lock paths from the training checkout at bdfecd855563d629e93893af5966df9bc57f3e40. Link its third_party to the same local simulator dependencies. Copy the local tactical.py to the staged terminal_10m package as v1_tactical.py. Place the six checkpoints at the paths in bench_compare.py. Retain the original Benchmark V1 directory and tactical binary. The evaluator checks hashes before running. Use fresh score directories when changing the code or inputs.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/target/compare363/python"
for cohort in 1 2; do
  for panel in A BC DEF; do
    BENCH_COHORT=$cohort .venv/bin/python python/sts2_rl/terminal_10m/bench_compare.py "$panel"
  done
done
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.bench_comparison_report
```

The [comparison data](comparison.json) contains the hashes, individual denominators, subgroup metrics, preference shifts, paired differences and intervals. Raw records and model weights remain local.
