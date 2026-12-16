# Iteration 9 Summary · Search Distillation & Combat-First Freeze

## Goal
Distill reproducible lookahead search into the 360K-parameter combat policy (expert iteration without model scaling), diagnose the Act 3 Boss bottleneck, and freeze an improved combat policy before retraining the macro policy in Iteration 10.

## Key Experiments & Findings
1. **Act 3 Boss Diagnosis** (`experiments/it09_diag/`):
   - 1000-run profile (It-08 + search, 71 victories): 401 deaths at Act 3 Boss, 204 at Act 2 Boss.
   - Targeting is not the issue (Queen target override: `+2.2% [-0.6, +5.0]`, n.s.); Test Subject Enrage stays ~2.
   - Resource levers on 1,542 Act 3 Boss starts show large deck upgrades (`+6%` to `+17%`) and 1.5x max HP (`+11%` to `+22%`) help substantially, while realistic single tweaks (+3 upgrades, -3 basics) move win rate only `0%` to `+5%`: Act 3 Boss is an accumulated deck-strength bottleneck.
2. **Combat Search Ceiling** (`experiments/it09_diag/search_ceiling.json`, 1,940 dev Elite/Boss starts):
   - Pure Combat v5: `69.9%` (Act 2 Boss `55.6%`, Act 3 Boss `10.7%`)
   - Current search (`B=3, K=6, D=18, conf=0.90`): `77.3%` (`+7.4%`)
   - Heavy search (`B=6, K=24, D=48, conf=1.01`): `80.0%` (`+10.1%`, Act 2 Boss `76.3%`, Act 3 Boss `24.9%`)
   - Adding worlds (`K=24`, `+2.2%`) and wider beam (`B=6`) capture nearly all headroom; depth 48 adds only `+0.2%`.
3. **Round 1 Distillation** (weak teacher `B=3, K=6, D=18`, `9,634` real starts, `179,136` decisions):
   - Best recipe E (`lr=2e-4, ep=10, kl=0.02, ow=2.0`) lifted pure dev win rate `69.9% -> 72.0%` (`+2.0% [+1.1, +2.9]`, 3/3 seeds significant); search `77.3% -> 77.8%`.
   - Value-head outcome regression did not improve search (`+0.0%` to `+0.1%`); critic ranking AUC is already `0.83–0.95`.
4. **Round 2 Strong-Teacher Distillation + Perturbed Starts + Boltzmann Loss**:
   - Widened training starts to `19,253` (`9,634` real + `9,619` perturbed copies via `it09_perturb.py`) and generated `448,025` decisions (`36,366` overrides) with the strong teacher (`B=6, K=24, D=18, conf=1.01`) from Distill E (`experiments/it09_data/targets_r2_strong/summary.json`).
   - Hard one-hot CE (`R2_A`) reached `73.2%` pure (`78.8%` with search), but broke `7.5%` of non-override decisions on near-ties (`gap < 0.05`).
   - Switching to **Boltzmann / MPO policy-improvement targets** (`q(c) ∝ p_old(c) * exp(Q_search(c) / 0.025)`, `gap_weight=5.0`, cosine LR; `R2_S2`) kept `95.6%` non-override agreement (KL only `0.059`) and lifted pure dev win rate to **`74.1%`** (`+4.1% [+2.9, +5.3]` vs Combat v5; seed 1: `73.5%`):
     - Act 2 Boss: `55.6% -> 66.4%` (`+10.8%`)
     - Act 3 Boss: `10.7% -> 15.7%` (`+5.0%`)
     - Act 1 Boss: `91.2% -> 92.9%` (`+1.7%`)
     - Hallway Act 2 Monsters (4,366 fights): `97.05% -> 97.32%` (`+0.27% [+0.02, +0.55]`, zero forgetting).
     - With reproducible `cur` search: `77.3% -> 78.2%` (`+0.9% [-0.1, +1.9]`).
   - All Round 2 sweeps plateaued at `73.1%–74.1%` even with `kl=0` on the training set itself, indicating the 360K combat model is near its distillation capacity limit (~6 pts below the 80% teacher).

## Frozen Package & ONNX Parity
- Package: `experiments/it09_combat_package/` (`model.onnx`, `1.50 MB`, `sha256=7c9087139a7d`)
- Parity: `120/120` Top-1 & Top-3 exact match, `max_prob_abs_diff = 8.79e-7`, `P95 = 0.144 ms` on CPU.

## Locked 100-Seed Blind 3-Act Benchmark (`experiments/it09_final/report.json`)
| Arm (It-08 Macro, 100 locked seeds) | Act 1 | Act 2 | Victories | Avg Floor | Deck | Relics | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| It-08 Full (Combat v5 · Pure) | 82% | 44% | 4 | 35.11 | 23.65 | 9.25 | — |
| **It-09 Combat + It-08 Macro (Pure)** | **91%** | **49%** | **5** | **36.93** | 24.05 | 9.99 | — |
| It-08 Full + Elite/Boss Search | 92% | 58% | 8 | 38.78 | 25.68 | 10.26 | 83 ms |
| **It-09 Combat + It-08 Macro + Elite/Boss Search** | **97%** | **63%** | **6** | **40.07** | 25.78 | 10.74 | 86 ms |

## Next (Iteration 10)
Freeze `experiments/it09_combat_package` and retrain the macro policy for stronger Act 3 decks (re-scanning card values under the stronger It-09 combat policy), or revisit combat model capacity if further pure-policy distillation headroom is desired.
