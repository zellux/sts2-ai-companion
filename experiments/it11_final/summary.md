# Iteration 11 Summary · Macro Search & Run-Value Distillation

**Stack**: It-09 combat (frozen) + It-11 macro (`experiments/it11_macro_package`, round 5 of expert iteration from the It-10 macro). Model sizes unchanged.

## Method
1. **Run value `V`**: 30,000 pure runs, 1.13M map-screen samples; held-out AUC 0.743 (Act 3 0.815). The It-10 PPO critic scores AUC 0.47 on the same data.
2. **Fair macro search**: at uncertain macro decisions (policy top-1 < 0.9), the top 3 candidates are played in 12 reseeded futures (`run_save` / `run_load` / `run_reseed`: hidden future replaced, visible state and current act map/Boss kept) for 4 floors and scored with `V`. The search overrides the policy only if the paired gain is > 0.005 and > 1.5 SE.
3. **Expert iteration**: 3,000 searched runs per round, distilled with CE to the search pick (override weight 3) + KL(teacher ‖ student), 4 epochs.

## Results
| Check | Result |
| --- | --- |
| Macro search vs pure (420 dev runs, It-10 macro) | Victories 5.0% → 9.05% (+4.05 [+1.4, +6.7]) |
| Pure Victories by round (fresh 3,000-run sets) | 5.6 → 9.8 → 13.0 → 17.1 → 20.4 → **23.5** → 23.4 (round 6 plateau) |
| Frozen | Round 5 (pre-registered rule: last round with a significant gain) |
| Locked 100 seeds, pure | **15** Victories vs 3 (+12 [+4, +20]), Act 2 59%, Act 1 85% |
| Locked 100 seeds, + Elite/Boss search | **28** Victories vs 9 (+19 [+9, +29]), Act 2 72% |
| Locked 100 seeds, + macro search | 27 Victories (~18 s per run) |
| ONNX | sha256 `fd60bfcca914…`, 80/80 top-1, CPU P95 0.140 ms |

## Negative / corrective findings
- Retraining `V` on newer policy runs raised AUC but not search quality (V3 − V1: Victories +0.2, Act 1 −2.7).
- Act 1 aggression (83% of Elites) is net positive: banning Act 1 Elites costs −3.9 Victories.
- Healing at ≥ 80% HP is not a bug: forcing Smith costs Act 2 −0.8.
- Stronger anchoring or per-screen up-weighting in distillation does not recover Act 1 without losing wins.
- Bit-exact parity of search data across code paths (sequential vs batched) and machines (Studio vs MBP).

## Next
Act 3 Bosses are 37% of deaths; search still adds +6 Victories on top of the frozen macro while the student reproduces only ~20% of overrides.
