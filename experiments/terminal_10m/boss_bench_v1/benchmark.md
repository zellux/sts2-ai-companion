# Fixed final Boss benchmark

Ironclad A0, Overgrowth. F7-340 reached 107 final fights in 128 fresh greedy starts. Only the final fight changes across rows.

Each entry has one greedy attempt and 3 sampled attempts. Sampled is the mean over draws. Union counts any win across greedy and sampled attempts with hindsight. Rescued counts greedy losses won by at least one draw. The final column divides rescues by all starts to show the potential impact of perfect selection within this budget.

| Checkpoint | Greedy | Sampled | Union | Rescued | Run gain (pp) |
|---|---:|---:|---:|---:|---:|
| F5-100 | 35/107 (32.7%) | 32.1% | 57/107 (53.3%) | 22/72 | 17.2 |
| F5-700 | 47/107 (43.9%) | 41.7% | 57/107 (53.3%) | 10/60 | 7.8 |
| F5-1800 | 60/107 (56.1%) | 54.8% | 72/107 (67.3%) | 12/47 | 9.4 |
| F6-210 | 64/107 (59.8%) | 53.3% | 72/107 (67.3%) | 8/43 | 6.2 |
| F7-260 | 67/107 (62.6%) | 52.6% | 77/107 (72.0%) | 10/40 | 7.8 |
| F7-340 | 68/107 (63.6%) | 59.2% | 76/107 (71.0%) | 8/39 | 6.2 |
| F7-360 | 67/107 (62.6%) | 56.7% | 78/107 (72.9%) | 11/40 | 8.6 |

## Attempt budget and consistency

Each additional draw is included in order, with perfect hindsight. The last column counts greedy wins lost on at least one sampled draw.

| Checkpoint | Greedy wins | +1 draws | +2 draws | +3 draws | Vulnerable wins |
|---|---:|---:|---:|---:|---:|
| F5-100 | 35 | 47 | 51 | 57 | 16 |
| F5-700 | 47 | 49 | 55 | 57 | 13 |
| F5-1800 | 60 | 67 | 70 | 72 | 13 |
| F6-210 | 64 | 68 | 70 | 72 | 19 |
| F7-260 | 67 | 72 | 76 | 77 | 26 |
| F7-340 | 68 | 72 | 73 | 76 | 16 |
| F7-360 | 67 | 68 | 74 | 78 | 20 |

## Paired changes

Percentage points among arrivals with 95% percentile intervals from 10,000 paired map resamples. These exploratory intervals have no multiple-comparison adjustment.

| Later minus earlier | Greedy gains / losses | Greedy | Sampled | Union |
|---|---:|---:|---:|---:|
| F5-700 vs F5-100 | 17 / 5 | +11.2 [+2.8, +19.6] | +9.7 [+3.1, +16.5] | +0.0 [-8.4, +8.4] |
| F5-1800 vs F5-700 | 17 / 4 | +12.1 [+3.7, +20.6] | +13.1 [+6.2, +19.9] | +14.0 [+6.5, +21.5] |
| F6-210 vs F5-1800 | 10 / 6 | +3.7 [-3.7, +11.2] | -1.6 [-7.8, +4.4] | +0.0 [-6.5, +6.5] |
| F7-260 vs F6-210 | 9 / 6 | +2.8 [-3.7, +10.3] | -0.6 [-6.5, +5.3] | +4.7 [-0.9, +11.2] |
| F7-340 vs F7-260 | 4 / 3 | +0.9 [-3.7, +5.6] | +6.5 [+0.9, +12.5] | -0.9 [-6.5, +4.7] |
| F7-360 vs F7-340 | 5 / 6 | -0.9 [-6.5, +5.6] | -2.5 [-7.5, +2.2] | +1.9 [-2.8, +6.5] |
| F7-360 vs F5-100 | 38 / 6 | +29.9 [+19.6, +40.2] | +24.6 [+17.4, +31.8] | +19.6 [+12.1, +28.0] |
| F7-360 vs F5-700 | 25 / 5 | +18.7 [+9.3, +28.0] | +15.0 [+8.4, +21.5] | +19.6 [+12.1, +27.1] |
| F7-360 vs F5-1800 | 11 / 4 | +6.5 [+0.0, +14.0] | +1.9 [-3.1, +6.9] | +5.6 [+0.9, +11.2] |
| F7-360 vs F6-210 | 12 / 9 | +2.8 [-5.6, +11.2] | +3.4 [-2.8, +10.0] | +5.6 [-0.9, +12.1] |
| F7-360 vs F7-260 | 7 / 7 | +0.0 [-6.5, +6.5] | +4.0 [-0.9, +9.3] | +0.9 [-4.7, +6.5] |

## Encounter breakdown

Cells show greedy wins / union wins. The last column counts entries where every tested attempt lost.

| Boss | Entries | F5-100 | F5-700 | F5-1800 | F6-210 | F7-260 | F7-340 | F7-360 | All lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AEONGLASS_BOSS | 36 | 18 / 25 | 21 / 24 | 26 / 29 | 26 / 29 | 28 / 30 | 28 / 30 | 29 / 30 | 6 |
| QUEEN_BOSS | 31 | 8 / 14 | 12 / 15 | 16 / 20 | 19 / 20 | 19 / 23 | 21 / 22 | 18 / 22 | 6 |
| TEST_SUBJECT_BOSS | 40 | 9 / 18 | 14 / 18 | 18 / 23 | 19 / 23 | 20 / 24 | 19 / 24 | 20 / 26 | 11 |
| Total | 107 | 35 / 57 | 47 / 57 | 60 / 72 | 64 / 72 | 67 / 77 | 68 / 76 | 67 / 78 | 23 |

## Where F7-360 lost

These groups overlap. Entry resources correlate with earlier play and build strength. The contrasts are descriptive. Other rescues exclude entries already recovered by the same checkpoint. Unresolved means no tested continuation won.

| Entry group | Entries | Greedy wins | Own rescues | Other rescues | Unresolved |
|---|---:|---:|---:|---:|---:|
| AEONGLASS_BOSS | 36 | 29 | 1 | 0 | 6 |
| QUEEN_BOSS | 31 | 18 | 4 | 3 | 6 |
| TEST_SUBJECT_BOSS | 40 | 20 | 6 | 3 | 11 |
| HP below 75% | 10 | 5 | 0 | 0 | 5 |
| HP at least 75% | 97 | 62 | 11 | 6 | 18 |
| 0–1 potions | 9 | 1 | 0 | 1 | 7 |
| 2+ potions | 98 | 66 | 11 | 5 | 16 |
| Total | 107 | 67 | 11 | 6 | 23 |

## Validation

| First seed index | Prefix decisions | Fight decisions | Input errors |
|---|---:|---:|---:|
| 0 | 11942 | 27869 | 0 |
| 32 | 11641 | 25188 | 0 |
| 64 | 11380 | 28718 | 0 |
| 96 | 11133 | 28952 | 0 |
