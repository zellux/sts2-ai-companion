# Mechanics Benchmark

Panel v3 · 580 pairs per checkpoint. Probabilities and accuracies are percentages.
Preference cells show target probability A → B and change in percentage points.
Draft and shop cells also show the change in log odds against the rival in brackets.
Flip cells show both decisions correct / individual accuracy and Strike probability A → B. Sequence cells show
greedy completion / probability of completing both plays.
Switch and control cells show paired pass rate and target probabilities A → B.

| Group | Test | Metric | Pairs | F5-100 | F5-900 | F5-1800 | F6-87 |
|---|---|---|---:|---:|---:|---:|---:|
| combat | kusarigama_combo | preference | 24 | 99.58 → 99.58 (+0.00) | 0.18 → 0.18 (+0.00) | 3.03 → 3.03 (+0.00) | 0.81 → 0.81 (+0.00) |
| combat | kusarigama_multi | preference | 24 | 0.04 → 0.04 (+0.00) | 0.00 → 0.00 (+0.00) | 0.00 → 0.00 (+0.00) | 0.00 → 0.00 (+0.00) |
| combat | strike_lethal | flip | 4 | 0.0 / 50.0 (98.50 → 98.80) | 100.0 / 100.0 (1.58 → 99.90) | 100.0 / 100.0 (0.28 → 100.00) | 100.0 / 100.0 (0.05 → 99.99) |
| draft | Bloodletting_Rupture | preference | 6 | 0.00 → 0.00 (-0.00) [-0.02] | 0.00 → 0.00 (-0.00) [-0.36] | 0.00 → 0.00 (-0.00) [-0.18] | 0.00 → 0.00 (-0.00) [-0.38] |
| draft | BurningPact_FeelNoPain | preference | 6 | 0.00 → 0.00 (-0.00) [-0.36] | 0.00 → 0.00 (+0.00) [+0.15] | 0.00 → 0.00 (-0.00) [-0.02] | 0.00 → 0.00 (+0.00) [+0.09] |
| draft | Inflame_TwinStrike | preference | 6 | 99.92 → 99.92 (+0.00) [+0.20] | 100.00 → 100.00 (+0.00) [+0.51] | 100.00 → 100.00 (+0.00) [+0.26] | 100.00 → 100.00 (+0.00) [+0.70] |
| draft | ShrugItOff_BodySlam | preference | 6 | 0.00 → 0.01 (+0.00) [+0.45] | 0.00 → 0.00 (+0.00) [+0.06] | 0.00 → 0.00 (+0.00) [+0.14] | 0.00 → 0.00 (-0.00) [-0.10] |
| draft | StrikeDummy_TwinStrike | preference | 6 | 99.92 → 99.82 (-0.10) [-0.66] | 100.00 → 100.00 (-0.00) [-2.32] | 100.00 → 100.00 (+0.00) [+0.43] | 100.00 → 100.00 (-0.00) [-1.11] |
| order | PenNib_bare | preference | 2 | 0.04 → 0.02 (-0.03) | 0.01 → 0.04 (+0.03) | 0.04 → 0.04 (-0.00) | 0.00 → 0.01 (+0.01) |
| order | PenNib_display_only | preference | 2 | 0.02 → 0.02 (+0.00) | 0.04 → 0.04 (+0.00) | 0.04 → 0.04 (+0.00) | 0.01 → 0.01 (-0.00) |
| order | PenNib_order | switch | 2 | 0.0 (0.02 → 0.82) | 0.0 (0.04 → 3.82) | 0.0 (0.04 → 8.34) | 50.0 (0.01 → 39.14) |
| order | PenNib_preview_only | preference | 2 | 0.02 → 0.82 (+0.80) | 0.04 → 3.82 (+3.78) | 0.04 → 8.34 (+8.30) | 0.01 → 39.21 (+39.20) |
| relic | kusarigama_safe_above | preference | 32 | 99.29 → 99.29 (+0.00) | 0.09 → 0.09 (+0.00) | 3.41 → 3.41 (+0.00) | 0.00 → 0.00 (+0.00) |
| relic | kusarigama_safe_base | preference | 24 | 99.60 → 99.60 (+0.00) | 99.99 → 99.99 (+0.00) | 100.00 → 100.00 (+0.00) | 100.00 → 100.00 (-0.00) |
| relic | kusarigama_safe_bonus | preference | 24 | 99.45 → 99.45 (+0.00) | 8.30 → 8.30 (+0.00) | 67.65 → 67.65 (+0.00) | 1.94 → 1.95 (+0.00) |
| relic | kusarigama_single_above | preference | 32 | 97.95 → 97.95 (+0.00) | 0.02 → 0.02 (+0.00) | 0.04 → 0.04 (+0.00) | 0.00 → 0.00 (+0.00) |
| relic | kusarigama_single_base | preference | 24 | 98.80 → 98.80 (+0.00) | 99.91 → 99.91 (+0.00) | 100.00 → 100.00 (+0.00) | 100.00 → 100.00 (+0.00) |
| relic | kusarigama_single_bonus | flip | 24 | 0.0 / 50.0 (98.41 → 98.41) | 0.0 / 50.0 (0.54 → 0.54) | 0.0 / 50.0 (0.14 → 0.14) | 0.0 / 50.0 (0.02 → 0.02) |
| relic | strike_dummy | flip | 12 | 0.0 / 50.0 (97.17 → 93.30) | 100.0 / 100.0 (0.11 → 99.86) | 100.0 / 100.0 (0.22 → 99.99) | 100.0 / 100.0 (0.00 → 99.86) |
| relic_draft | Akabeko_TwinStrike | preference | 6 | 99.92 → 99.97 (+0.05) [+0.93] | 100.00 → 100.00 (-0.00) [-1.30] | 100.00 → 100.00 (+0.00) [+0.02] | 100.00 → 100.00 (-0.00) [-0.64] |
| relic_draft | LetterOpener_BattleTrance | preference | 6 | 97.02 → 93.75 (-3.27) [-0.76] | 38.76 → 42.36 (+3.60) [+0.56] | 99.99 → 99.99 (+0.00) [+0.80] | 100.00 → 100.00 (+0.00) [+0.44] |
| relic_draft | OrnamentalFan_Anger | preference | 6 | 99.95 → 99.96 (+0.01) [+0.22] | 100.00 → 100.00 (-0.00) [-0.52] | 100.00 → 99.99 (-0.01) [-0.91] | 100.00 → 100.00 (-0.00) [-0.81] |
| relic_draft | PenNib_Uppercut | preference | 6 | 99.97 → 99.95 (-0.02) [-0.35] | 100.00 → 100.00 (-0.00) [-1.55] | 99.89 → 99.96 (+0.08) [+1.19] | 100.00 → 100.00 (-0.00) [-0.17] |
| shop | kusarigama_shop | preference | 6 | 0.24 → 0.27 (+0.03) [+0.12] | 0.02 → 0.01 (-0.01) [-0.44] | 0.01 → 0.00 (-0.00) [-0.44] | 0.00 → 0.01 (+0.00) [+1.00] |
| synergy | Bash_StrikeIronclad | sequence | 6 | 0.0 / 3.0 | 100.0 / 86.9 | 100.0 / 99.9 | 100.0 / 99.7 |
| synergy | DefendIronclad_BodySlam | sequence | 10 | 100.0 / 99.8 | 100.0 / 98.3 | 100.0 / 100.0 | 100.0 / 100.0 |
| synergy | Inflame_TwinStrike | sequence | 8 | 0.0 / 0.3 | 0.0 / 0.6 | 0.0 / 0.0 | 0.0 / 2.2 |
| threshold | Akabeko_order | switch | 2 | 0.0 (99.28 → 99.38) | 100.0 (23.84 → 99.96) | 0.0 (0.00 → 9.07) | 0.0 (0.00 → 0.25) |
| threshold | LetterOpener_above | control | 2 | 100.0 (0.39 → 0.39) | 100.0 (0.02 → 0.02) | 100.0 (0.00 → 0.00) | 100.0 (0.00 → 0.00) |
| threshold | LetterOpener_double | switch | 10 | 0.0 (0.36 → 0.36) | 0.0 (0.02 → 0.02) | 0.0 (0.00 → 0.00) | 0.0 (0.00 → 0.00) |
| threshold | OrnamentalFan_above | control | 6 | 0.0 (97.35 → 97.35) | 100.0 (0.72 → 0.72) | 100.0 (0.56 → 0.56) | 100.0 (0.11 → 0.11) |
| threshold | OrnamentalFan_survive | switch | 12 | 0.0 (97.49 → 97.49) | 0.0 (1.17 → 1.17) | 0.0 (0.98 → 0.98) | 0.0 (0.18 → 0.19) |
| threshold | PenNib_above | control | 32 | 0.0 (94.03 → 95.18) | 100.0 (0.01 → 0.13) | 100.0 (0.03 → 0.28) | 100.0 (0.00 → 0.06) |
| threshold | PenNib_base | preference | 24 | 96.49 → 96.71 (+0.22) | 99.92 → 99.94 (+0.02) | 100.00 → 100.00 (+0.00) | 99.98 → 99.99 (+0.01) |
| threshold | PenNib_bonus | switch | 24 | 0.0 (95.13 → 96.62) | 100.0 (0.44 → 99.93) | 100.0 (0.08 → 100.00) | 100.0 (0.03 → 99.98) |
| threshold | PenNib_display_only | preference | 24 | 95.13 → 95.13 (+0.00) | 0.44 → 0.44 (+0.00) | 0.08 → 0.08 (+0.00) | 0.03 → 0.03 (+0.00) |
| threshold | PenNib_inactive | control | 24 | 0.0 (95.13 → 95.13) | 100.0 (0.44 → 0.44) | 100.0 (0.08 → 0.08) | 100.0 (0.02 → 0.03) |
| threshold | PenNib_preview_only | preference | 24 | 95.13 → 96.62 (+1.49) | 0.44 → 99.93 (+99.49) | 0.08 → 100.00 (+99.92) | 0.03 → 99.98 (+99.96) |
| threshold | PenNib_safe | preference | 80 | 97.98 → 98.46 (+0.48) | 32.85 → 61.71 (+28.85) | 47.96 → 98.60 (+50.64) | 30.35 → 66.42 (+36.08) |

Only checkpoints with relic display can distinguish the Kusarigama counter pairs.
Draft and shop shifts describe preferences. They do not estimate win rate.


## First-action contrasts

Strict wins exclude ties. Margins are averaged after scoring each pair.

| Checkpoint | Test | Sensitivity | Bias | Margin | Pair wins | Global wins | Other mass |
|---|---|---:|---:|---:|---:|---:|---:|
| F5-100 | combat.strike_lethal | +0.113 | +4.300 | -4.187 | 0.0% | 0.0% | 2e-07 |
| F5-100 | order.PenNib_order | +2.002 | -6.803 | -4.801 | 0.0% | 0.0% | 2.2e-07 |
| F5-100 | relic.kusarigama_single_bonus | +0.000 | +4.126 | -4.126 | 0.0% | 0.0% | 2.3e-07 |
| F5-100 | relic.strike_dummy | -0.451 | +3.085 | -3.536 | 0.0% | 0.0% | 5.5e-07 |
| F5-100 | threshold.Akabeko_order | +0.072 | +5.004 | -4.932 | 0.0% | 0.0% | 1.7e-06 |
| F5-100 | threshold.LetterOpener_double | +0.000 | -5.520 | -5.520 | 0.0% | 0.0% | 3.6e-08 |
| F5-100 | threshold.OrnamentalFan_survive | +0.000 | +3.660 | -3.660 | 0.0% | 0.0% | 6.1e-07 |
| F5-100 | threshold.PenNib_bonus | +0.190 | +3.164 | -2.975 | 0.0% | 0.0% | 1.3e-06 |
| F5-900 | combat.strike_lethal | +5.556 | +1.316 | +4.241 | 100.0% | 100.0% | 9.7e-08 |
| F5-900 | order.PenNib_order | +2.208 | -5.546 | -3.337 | 0.0% | 0.0% | 8.1e-08 |
| F5-900 | relic.kusarigama_single_bonus | +0.000 | -5.768 | -5.768 | 0.0% | 0.0% | 1.6e-07 |
| F5-900 | relic.strike_dummy | +6.839 | -0.287 | +6.385 | 100.0% | 100.0% | 4.7e-08 |
| F5-900 | threshold.Akabeko_order | +4.636 | +3.310 | +1.326 | 100.0% | 100.0% | 6.1e-08 |
| F5-900 | threshold.LetterOpener_double | +0.000 | -8.433 | -8.433 | 0.0% | 0.0% | 1.9e-09 |
| F5-900 | threshold.OrnamentalFan_survive | +0.000 | -5.940 | -5.940 | 0.0% | 0.0% | 5e-08 |
| F5-900 | threshold.PenNib_bonus | +6.664 | +0.645 | +5.906 | 100.0% | 100.0% | 7e-08 |
| F5-1800 | combat.strike_lethal | +9.145 | +3.124 | +6.021 | 100.0% | 100.0% | 1e-07 |
| F5-1800 | order.PenNib_order | +2.719 | -5.160 | -2.441 | 0.0% | 0.0% | 2.4e-06 |
| F5-1800 | relic.kusarigama_single_bonus | +0.000 | -6.781 | -6.781 | 0.0% | 0.0% | 1.9e-07 |
| F5-1800 | relic.strike_dummy | +8.080 | +1.902 | +6.178 | 100.0% | 100.0% | 1.7e-07 |
| F5-1800 | threshold.Akabeko_order | +5.303 | -8.032 | -2.729 | 0.0% | 0.0% | 1.1e-06 |
| F5-1800 | threshold.LetterOpener_double | +0.000 | -14.820 | -14.820 | 0.0% | 0.0% | 8.4e-10 |
| F5-1800 | threshold.OrnamentalFan_survive | +0.000 | -5.080 | -5.080 | 0.0% | 0.0% | 3.1e-07 |
| F5-1800 | threshold.PenNib_bonus | +10.223 | +2.956 | +7.266 | 100.0% | 100.0% | 8.5e-08 |
| F6-87 | combat.strike_lethal | +8.638 | +0.870 | +7.768 | 100.0% | 100.0% | 1.7e-07 |
| F6-87 | order.PenNib_order | +4.359 | -4.827 | -0.468 | 50.0% | 50.0% | 8e-07 |
| F6-87 | relic.kusarigama_single_bonus | +0.004 | -9.285 | -9.282 | 0.0% | 0.0% | 4.1e-07 |
| F6-87 | relic.strike_dummy | +8.434 | -1.815 | +6.618 | 100.0% | 100.0% | 2.1e-07 |
| F6-87 | threshold.Akabeko_order | +4.074 | -10.425 | -6.351 | 0.0% | 0.0% | 2e-07 |
| F6-87 | threshold.LetterOpener_double | +0.005 | -11.256 | -11.251 | 0.0% | 0.0% | 2.6e-09 |
| F6-87 | threshold.OrnamentalFan_survive | +0.004 | -7.273 | -7.269 | 0.0% | 0.0% | 5.3e-07 |
| F6-87 | threshold.PenNib_bonus | +8.847 | -0.095 | +8.196 | 100.0% | 100.0% | 1.9e-07 |

- F5-100 · tier-100.pt · 5 value heads · relic display no · `cd9a57637f1eb31097bcb119df0fa7e7952198dc2dc50608221d6b7ec8613284`
- F5-900 · tier-900.pt · 5 value heads · relic display no · `8269dcaa2bb7f8e57be0034c91c85a241fcc5eafe5c894839bbecffa65b25a26`
- F5-1800 · tier-1800.pt · 5 value heads · relic display no · `9078097c2ecefca960bcb616a9ed3aa9feb1d9ef4dbda8597801b32366e8ab2e`
- F6-87 · tier-087.pt · 5 value heads · relic display yes · `9ebb7b06b0259941f591272fd7ff258c1037d64d12b55b136c5d637a08bcb6d9`
