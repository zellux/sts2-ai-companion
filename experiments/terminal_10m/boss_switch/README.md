# Switching only the final boss to It-09

**Keep F8 R52 as actor.** On 2,000 fresh Ironclad A0 starts, adding search to F8 gained 75 victories. Handing the fight to the dedicated It-09 model with search lost 77 relative to plain F8. The online default was left untouched. [Methods and commands](methods.md) · [Machine-readable results](results.json) · [Chinese brief](brief.zh.txt)

## Full runs

The policy before the final boss is identical. All 265 early losses stay in every denominator. The 1,735 openings come from F8 itself. All four continuations return to F8 after combat. Gains and losses count seeds whose terminal result flipped against plain F8.

| Final combat | Wins | Losses | Win rate | Gained / lost | Change, pp (paired 95% interval) |
|---|---:|---:|---:|---:|---:|
| F8 R52 | 1,052 | 948 | 52.60% | — | — |
| F8 + search | 1,127 | 873 | 56.35% | 127 / 52 | +3.75 [+2.45, +5.05] |
| It-09 | 847 | 1,153 | 42.35% | 75 / 280 | −10.25 [−12.05, −8.50] |
| It-09 + search | 975 | 1,025 | 48.75% | 127 / 204 | −3.85 [−5.65, −2.10] |

Search helped both policies. It-09 with search flipped 179 losses into wins and 51 wins into losses against It-09 alone (+6.40 pp, +4.95 to +7.85). At equal maximum search budget it lost 7.60 pp to F8 with search (89 gains and 241 losses, −9.35 to −5.85). These results are specific to the adapter, held-out F8 distribution and search budget. A candidate follow-up is a latency-constrained F8 search on another fresh split.

## Fixed final entries

Each cell gives wins out of the row's count. The last two columns compare each searched arm with plain F8 using paired gain/loss counts and percentage-point intervals.

| Encounter | n | F8 | F8 search | It-09 | It-09 search | F8 search change | It-09 search change |
|---|---:|---:|---:|---:|---:|---|---|
| Test Subject | 580 | 238 | 256 | 166 | 198 | 45/27, +3.10 [0.17, 6.03] | 49/89, −6.90 [−10.86, −2.93] |
| Aeonglass | 570 | 429 | 458 | 365 | 403 | 38/9, +5.09 [2.81, 7.37] | 28/54, −4.56 [−7.72, −1.58] |
| Queen | 585 | 385 | 413 | 316 | 374 | 44/16, +4.79 [2.22, 7.35] | 50/61, −1.88 [−5.47, 1.71] |
| Overall | 1,735 | 1,052 | 1,127 | 847 | 975 | 127/52, +4.32 [2.82, 5.82] | 127/204, −4.44 [−6.46, −2.42] |

Conditional survival was 60.63%, 64.96%, 48.82% and 56.20%, respectively. In Test Subject fights every arm saw all three forms in the sample. In the same column order, 556, 556, 510 and 515 fights included decisions against the third form. On the first 128 starts, local Act 1 wins were 127/128, 128/128, 123/128 and 125/128. Act 2 wins were 120/125, 122/125, 115/125 and 115/125. These are supplementary fixed fights only.

## Search cost and routing checks

| Arm | Decisions | Searches | Overrides | Branches | Simulated steps | Mean / p95 ms | Fights per worker second |
|---|---:|---:|---:|---:|---:|---:|---:|
| F8 | 59,406 | 0 | 0 | 0 | 0 | 5.71 / 12.60 | 4.80 |
| F8 search | 58,871 | 27,743 | 3,228 | 221,944 | 1,626,705 | 86.97 / 235.53 | 0.34 |
| It-09 | 59,032 | 0 | 0 | 0 | 0 | 1.36 / 5.23 | 17.51 |
| It-09 search | 58,700 | 22,091 | 2,769 | 176,728 | 1,319,231 | 27.79 / 116.68 | 1.05 |

F8 search costs about 15 times the mean decision latency of plain F8. Timing includes skipped searches under concurrent Mac CPU load. There were zero illegal actions, timeouts or strict input errors. The reference matched the complete greedy action sequence at all 1,735 entries. Independent replay verified all 6,940 final continuations and 240,011 actions including post-fight actions. Registry and RNG tests passed.

It-09 fell back to F8 on 7,896/59,032 real decisions (13.38%). It-09 search used the F8 prior on 8,066/58,700 (13.74%) and the F8 rollout actor on 164,499/1,142,503 simulated choices (14.40%). The 8,066 real cases comprised 4,872 hand, 74 selection, 1,101 potion identity and 2,019 capacity cases. All capacity cases involved more than three potions. No action type was dropped. The searched specialist arm executed 4,809 potion actions, 1,393 picks, 19 selection completions and 30,380 targeted actions. Its frozen eight-relic limit was exceeded on 58,599 observations. Legacy pile and power channels occurred in 24,017 and 1,564 observations, including fallback states. This limits extrapolation to a retrained specialist.

## Representative first changes

These are the first matching Test Subject examples in seed order. Subsequent moves may also differ. The branch scores are short-horizon estimates.

- BOSSSW1000023, F8 search, turn one. Setup Strike (prior 0.380) gave way to Droplet of Precognition (0.275) with mean branch scores 0.169 and 0.382. F8 lost and F8 search won.
- BOSSSW1000148, F8 search, turn one. Fight Me (0.705) gave way to Hellraiser (0.197) with scores 0.572 and 0.746. The search arm lost a previously won fight.
- BOSSSW1000011, It-09 search, turn one. Skill Potion replaced Anger and recovered a loss. Plain F8 also won.
- BOSSSW1000082, It-09 search, turn one. Pommel Strike replaced Hellraiser and lost a previously won fight.
