# Iteration 10 Summary · Deck × Relic Combinations, Act 3 Boss Potential & Oracle Ceiling

## Goal
With It-09 combat frozen, find what an Act 3 deck needs (cards, relics, combinations) and retrain the macro toward it.

## Key Findings
1. **Combinations** (`experiments/it10_diag/combo_*`): 1.15M random-edit fights on 4,483 real Boss starts. A set transformer does not beat a converged additive model (`+0.0014` nats [−0.006, +0.009]). Targeted pair grid (740K fights): no card+card synergy among 18 classic pairs; on the logit scale the significant card+relic effects are mostly negative (Demon Form + Brimstone `−0.67`, Strength sources stack sub-additively); a few small positives (Bludgeon + Snecko Eye `+0.27`).
2. **Single items**: relics dominate (Act 3 Boss: Crossbow `+26.6%`, Lizard Tail `+26.2%`, Demon Form+ `+15.5%`, Sai `+15.0%`; most cards `+2…5%`).
3. **Whole runs**: Act 3 Ancient pick by Boss-fight value `+0.24%` Victories (n.s.), by cross-fitted whole-run value `+1.15%` [+0.19, +2.16]; forced Demon Form `+9.3%` Victories per run when taken in Act 3, `+0.58%` over all runs.
4. **Oracle ceiling** (`oracle_ceiling_act{2,3}.json`): clairvoyant search recovers half of Act 2 Boss losses (`66% → 83%`) but under a fifth of Act 3 Boss losses (`13.7% → 29.4%`). The Act 3 wall is deck building, not combat play.
5. **Exploration**: every macro gives Demon Form ~1% probability; 0 takes in ~250 offers per 1000 runs.

## Macro (Act 3 Boss potential on It-09 combat)
| Arm | 2000 fresh runs ΔVictory (seeds 0/1/2) | mean ΔAct 2 |
| --- | --- | ---: |
| control | +0.1 / −0.7 / +1.2 | +1.6% |
| cards | +0.9 / −0.6 / +1.9 [+0.7, +3.1] | +2.9% |
| relics | +0.1 / +0.5 / +1.5 | +1.8% |

Frozen: cards seed 2 (median dev seed, rule fixed before the confirmation) → `experiments/it10_macro_package` (`sha256=fe5e484d620e`, 80/80 Top-1, P95 0.139 ms).

## Locked 100-Seed Test (run once, It-09 combat)
| Arm | Act 1 | Act 2 | Victories | Avg Floor |
| --- | ---: | ---: | ---: | ---: |
| It-08 Macro (Pure) | 91% | 49% | 5 | 36.93 |
| It-10 Macro (Pure) | 91% | 59% | 3 | 38.81 |
| It-08 Macro + Elite/Boss Search | 97% | 63% | 6 | 40.07 |
| It-10 Macro + Elite/Boss Search | 95% | 65% | **9** | 40.75 |

All 100-run Δ CIs include 0; the 2000-run confirmation is the better estimate.

## Next (Iteration 11)
Pure Victories have been flat at ~5% for four iterations. Change method: learned run-value function + rollout search at macro decisions + distillation into the macro.
