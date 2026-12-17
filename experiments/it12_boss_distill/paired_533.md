# F5 tier 533 paired inference search evaluation

17 December 2026. **Keep greedy F5 as the default.** Final Boss search gained four net wins on 500 fresh maps. Only ten outcomes changed. The paired evidence is inconclusive (two-sided exact McNemar p = 0.344). The additional 400 maps yielded 73 versus 75 wins, five gains and three losses (p = 0.727).

| Metric | Greedy | Greedy with search |
|---|---:|---:|
| Full-run victories | 88/500 (17.60%) | 92/500 (18.40%) |
| Mean floors cleared | 41.156 | 41.164 |
| Final Boss wins given arrival | 88/329 (26.75%) | 92/329 (27.96%) |
| Defeats | 400 | 396 |
| Step limits | 12 | 12 |

| Encounter | Arrivals | Greedy wins | Search wins | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| AEONGLASS_BOSS | 113 | 54 | 54 | 2 | 2 |
| QUEEN_BOSS | 113 | 18 | 20 | 3 | 1 |
| TEST_SUBJECT_BOSS | 103 | 16 | 18 | 2 | 0 |

Search changed 48 of 1,111 decisions across 41 games. All comparisons completed. Seven losses became victories and three wins became losses. The small floor change follows from acting only at the last fight. All 12 step limits occurred before the final Boss at 35–44 cleared floors. Excluding the same 12 maps gives 88/488 vs 92/488. Investigate greedy action loops before the next evaluation. Their cause remains unverified.

The RTX 4090 also ran F5 training. The shared portion took 164.66 s, with final fights taking 12.76 s greedy and 92.59 s searched. Adding the shared time to each gives an estimated 177.42 vs 257.25 s of batched play (+45%). This excludes setup and is sensitive to concurrent load. It does not measure interactive latency. The 500 paired maps represent 1,000 outcomes with shared pre-Boss simulation.

## Design and reproducibility

The production comparator is greedy F5 without search. Freeze tier 533 before the next training update. Use Ironclad A0, Overgrowth, and fresh seeds IT12PAIR0 through IT12PAIR499. The Stage 6 development, blind and milestone panels remain separate. Neither branch uses distilled weights. Both share the same trajectory up to the final Boss, so early losses count in both denominators. Restore and verify the exact saved state for each branch. Compare the most probable legal action with the runner-up only in final Boss combat, starting at zero-based action 4 and every eight actions thereafter, skipping forced decisions, up to six comparisons.

For each comparison, each action receives the same four determinized worlds. Frozen F5 plays greedily after the candidate action. Choose the runner-up only for strictly more wins, retaining the default for ties or incomplete rollouts. A fight on the real map can still turn out differently. We checked that all pairs without a changed action had identical outcomes.

The first 100 maps yielded 15 baseline and 17 search wins. After observing only two discordant pairs, we fixed a further 400 maps with unchanged search settings. The first attempt at the extension stopped on a step limit. We restarted the same extension with truncation recorded as a non-victory in both arms for shared prefixes. The original 100 had zero truncations. The combined exact McNemar result is descriptive given the interim look. The additional 400 maps are reported separately.

Use the saved copy matching the SHA-256 in the [paired summary](paired_533.json). The original rolling checkpoint may have rotated away. These commands use fresh output paths.

```bash
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
d=target/it12_eval
w=$d/tier-533.pt
$py -m sts2_rl.optim.it12_boss_eval "$w" "$d/first-replay.json"
$py -m sts2_rl.optim.it12_boss_eval "$w" "$d/more-replay.json" --start 100 --count 400
$py -m sts2_rl.optim.it12_paired_report "$d/first-replay.json" "$d/more-replay.json"
```
