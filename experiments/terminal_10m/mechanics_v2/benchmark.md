# Mechanics Benchmark

Panel v2 · 572 pairs per checkpoint. Probabilities and accuracies are percentages.
Preference cells show target probability A → B and change in percentage points.
Draft and shop cells also show the change in log odds against the rival in brackets.
Flip cells show both decisions correct / individual accuracy and Strike probability A → B. Sequence cells show
greedy completion / probability of completing both plays.
Switch and control cells show paired pass rate and target probabilities A → B.

| Group | Test | Metric | Pairs | F5-960 | F5-980 | F5-1220 | F5-1757 |
|---|---|---|---:|---:|---:|---:|---:|
| combat | kusarigama_combo | preference | 24 | 2.97 → 2.97 (+0.00) | 0.50 → 0.50 (+0.00) | 0.06 → 0.06 (+0.00) | 35.79 → 35.79 (+0.00) |
| combat | kusarigama_multi | preference | 24 | 0.01 → 0.01 (+0.00) | 0.00 → 0.00 (+0.00) | 0.00 → 0.00 (+0.00) | 0.00 → 0.00 (+0.00) |
| combat | strike_lethal | flip | 4 | 100.0 / 100.0 (6.49 → 98.74) | 100.0 / 100.0 (0.78 → 99.86) | 100.0 / 100.0 (0.10 → 100.00) | 50.0 / 75.0 (44.93 → 100.00) |
| draft | Bloodletting_Rupture | preference | 6 | 0.06 → 0.04 (-0.02) [-0.32] | 0.01 → 0.01 (-0.00) [-0.25] | 0.00 → 0.00 (-0.00) [-0.09] | 0.00 → 0.00 (-0.00) [-0.54] |
| draft | BurningPact_FeelNoPain | preference | 6 | 0.00 → 0.00 (-0.00) [-0.07] | 0.00 → 0.00 (+0.00) [+0.38] | 0.00 → 0.00 (+0.00) [+0.30] | 0.00 → 0.00 (-0.00) [-0.07] |
| draft | Inflame_TwinStrike | preference | 6 | 99.97 → 99.99 (+0.02) [+0.74] | 99.94 → 99.98 (+0.04) [+1.25] | 99.98 → 99.99 (+0.01) [+0.76] | 100.00 → 100.00 (-0.00) [-0.08] |
| draft | ShrugItOff_BodySlam | preference | 6 | 0.00 → 0.00 (+0.00) [+0.65] | 0.00 → 0.00 (+0.00) [+0.56] | 0.00 → 0.00 (-0.00) [-0.42] | 0.00 → 0.00 (+0.00) [+0.18] |
| draft | StrikeDummy_TwinStrike | preference | 6 | 99.94 → 99.79 (-0.15) [-1.07] | 99.88 → 99.66 (-0.22) [-0.92] | 100.00 → 100.00 (-0.00) [-0.41] | 100.00 → 100.00 (+0.00) [+0.58] |
| relic | kusarigama_safe_above | preference | 32 | 0.25 → 0.25 (+0.00) | 0.00 → 0.00 (+0.00) | 6.33 → 6.33 (+0.00) | 97.61 → 97.61 (+0.00) |
| relic | kusarigama_safe_base | preference | 24 | 99.99 → 99.99 (+0.00) | 100.00 → 100.00 (+0.00) | 100.00 → 100.00 (+0.00) | 100.00 → 100.00 (+0.00) |
| relic | kusarigama_safe_bonus | preference | 24 | 20.44 → 20.44 (+0.00) | 0.05 → 0.05 (+0.00) | 72.41 → 72.41 (+0.00) | 100.00 → 100.00 (+0.00) |
| relic | kusarigama_single_above | preference | 32 | 0.62 → 0.62 (+0.00) | 0.07 → 0.07 (+0.00) | 0.01 → 0.01 (+0.00) | 0.02 → 0.02 (+0.00) |
| relic | kusarigama_single_base | preference | 24 | 98.99 → 98.99 (+0.00) | 99.90 → 99.90 (+0.00) | 100.00 → 100.00 (+0.00) | 100.00 → 100.00 (+0.00) |
| relic | kusarigama_single_bonus | flip | 24 | 0.0 / 50.0 (3.27 → 3.27) | 0.0 / 50.0 (0.41 → 0.41) | 0.0 / 50.0 (0.04 → 0.04) | 0.0 / 50.0 (11.67 → 11.67) |
| relic | strike_dummy | flip | 12 | 100.0 / 100.0 (2.73 → 98.03) | 100.0 / 100.0 (0.26 → 98.69) | 100.0 / 100.0 (0.01 → 100.00) | 100.0 / 100.0 (1.20 → 100.00) |
| relic_draft | Akabeko_TwinStrike | preference | 6 | 99.94 → 99.98 (+0.04) [+0.56] | 99.88 → 99.95 (+0.07) [+1.05] | 100.00 → 100.00 (-0.00) [-1.25] | 100.00 → 100.00 (-0.00) [-1.29] |
| relic_draft | LetterOpener_BattleTrance | preference | 6 | 99.88 → 99.89 (+0.01) [+0.16] | 99.88 → 99.94 (+0.05) [+0.27] | 27.21 → 33.04 (+5.83) [+2.80] | 92.90 → 99.97 (+7.07) [+2.72] |
| relic_draft | OrnamentalFan_Anger | preference | 6 | 99.98 → 99.98 (+0.00) [-0.64] | 99.98 → 99.98 (+0.00) [-0.48] | 100.00 → 100.00 (-0.00) [-1.66] | 100.00 → 100.00 (-0.00) [-0.77] |
| relic_draft | PenNib_Uppercut | preference | 6 | 99.97 → 99.98 (+0.00) [-0.80] | 99.99 → 100.00 (+0.01) [+0.23] | 100.00 → 100.00 (-0.00) [-0.37] | 99.98 → 99.98 (+0.00) [+0.28] |
| shop | kusarigama_shop | preference | 6 | 0.01 → 0.01 (-0.00) [-0.16] | 0.05 → 0.02 (-0.03) [-1.13] | 0.00 → 0.00 (-0.00) [-1.10] | 0.01 → 0.00 (-0.01) [-1.79] |
| synergy | Bash_StrikeIronclad | sequence | 6 | 100.0 / 94.3 | 100.0 / 98.5 | 100.0 / 94.1 | 100.0 / 100.0 |
| synergy | DefendIronclad_BodySlam | sequence | 10 | 100.0 / 99.8 | 100.0 / 99.1 | 100.0 / 98.8 | 100.0 / 100.0 |
| synergy | Inflame_TwinStrike | sequence | 8 | 0.0 / 8.5 | 0.0 / 2.9 | 0.0 / 0.0 | 0.0 / 0.0 |
| threshold | Akabeko_order | switch | 2 | 100.0 (0.02 → 95.56) | 0.0 (0.00 → 20.24) | 100.0 (0.01 → 99.21) | 0.0 (0.00 → 2.77) |
| threshold | LetterOpener_above | control | 2 | 100.0 (0.37 → 0.37) | 100.0 (0.09 → 0.09) | 100.0 (0.00 → 0.00) | 100.0 (0.00 → 0.00) |
| threshold | LetterOpener_double | switch | 10 | 0.0 (0.28 → 0.28) | 0.0 (0.04 → 0.04) | 0.0 (0.00 → 0.00) | 0.0 (0.00 → 0.00) |
| threshold | OrnamentalFan_above | control | 6 | 100.0 (5.66 → 5.66) | 100.0 (1.42 → 1.42) | 100.0 (0.04 → 0.04) | 83.3 (22.19 → 22.19) |
| threshold | OrnamentalFan_survive | switch | 12 | 0.0 (6.84 → 6.84) | 0.0 (1.66 → 1.66) | 0.0 (0.10 → 0.10) | 0.0 (36.93 → 36.93) |
| threshold | PenNib_above | control | 32 | 100.0 (0.49 → 1.83) | 100.0 (0.13 → 0.49) | 100.0 (0.01 → 0.09) | 81.2 (0.04 → 19.87) |
| threshold | PenNib_base | preference | 24 | 98.81 → 99.05 (+0.24) | 99.60 → 99.70 (+0.10) | 100.00 → 100.00 (+0.00) | 100.00 → 100.00 (-0.00) |
| threshold | PenNib_bonus | switch | 24 | 100.0 (3.02 → 98.66) | 100.0 (0.84 → 99.54) | 100.0 (0.05 → 100.00) | 95.8 (6.06 → 100.00) |
| threshold | PenNib_display_only | preference | 24 | 3.02 → 3.02 (+0.00) | 0.84 → 0.84 (+0.00) | 0.05 → 0.05 (+0.00) | 6.06 → 6.06 (+0.00) |
| threshold | PenNib_inactive | control | 24 | 100.0 (3.02 → 3.02) | 100.0 (0.84 → 0.84) | 100.0 (0.05 → 0.05) | 95.8 (6.06 → 6.06) |
| threshold | PenNib_preview_only | preference | 24 | 3.02 → 98.66 (+95.64) | 0.84 → 99.54 (+98.70) | 0.05 → 100.00 (+99.95) | 6.06 → 100.00 (+93.94) |
| threshold | PenNib_safe | preference | 80 | 37.08 → 65.56 (+28.47) | 30.45 → 60.33 (+29.87) | 53.79 → 95.49 (+41.71) | 97.95 → 100.00 (+2.05) |

Only checkpoints with relic display can distinguish the Kusarigama counter pairs.
Draft and shop shifts describe preferences. They do not estimate win rate.

- F5-960 · tier-960.pt · 5 value heads · relic display no · `e25283a091a1cd02adf9f31ce739a1c0868ce93c115020b6f8c02ce222716876`
- F5-980 · tier-980.pt · 5 value heads · relic display no · `dc0afdcc0a668011cf394ab641aa0e512f959c5dd28e7f3e03f24a79c54724d0`
- F5-1220 · tier-1220.pt · 5 value heads · relic display no · `f936e435c19fbb591c442f24ba777720d044166fb66c09e5a384d28c5de0cb55`
- F5-1757 · tier-1757.pt · 5 value heads · relic display no · `b7d31a839cfca895dfca2cc2bf3f5099d60a7d1bcbeec652c3c5d5dfbdd19055`
