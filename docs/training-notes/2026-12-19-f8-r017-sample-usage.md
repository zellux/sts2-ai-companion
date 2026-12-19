# F8 R17 · More decisions reached PPO updates, with little change on fixed seeds

- **Recorded** 2026-12-19 11:42:21 −08:00 (analysis snapshot, during R18 updates).
- **Evidence** F7 v3 R347–363 versus F8 R1–17 for training, F7 v3 R363 versus F8 R17 for fixed development runs.
- **Lineage** F8 arm C started from F7 v3 R363 at F6HUD293376. Each training window covers 8,704 games on consecutive, different seeds.

## Observations

F8 won 399 more training games in the same number of starts. The largest change came late in the run. More games reached the final Boss, and the policy won a larger share of those fights.

| Measure | F7 v3 R347–363 | F8 R1–17 |
|---|---:|---:|
| Training victories | 3,883 (44.61%) | 4,282 (49.20%) |
| Act 2 cleared | 84.88% | 86.94% |
| Final Boss reached | 81.69% | 84.13% |
| Victory given final Boss arrival | 54.61% | 58.47% |
| Rounds stopped early by KL | 14/17 | 4/17 |
| Collected decisions used for gradients | 50.54% | 89.06% |
| Decisions used per second of training | 1,033 | 1,487 |
| Mean seconds per round | 98.9 | 122.4 |
| Training victories per hour | 8,318 | 7,411 |

The [window totals and paired outcomes](../../experiments/it16_f8/r017_comparison.json) use summed round times for both throughput measures. F8 checked 3,473,200 decisions with zero input errors or truncated games. Its learning rate rose from 4e-6 to 4.4e-6 after R5 and to 4.84e-6 after R10. It held at R15.

## Interpretation

The [R9 analysis](2026-12-19-f8-kl-early-stops.md) asked whether using more samples also produced more wins per hour. Through R17, PPO processed more decisions per second, but longer rounds reduced training wins per hour. The minibatch size, KL probe size and learning rate schedule changed together. This comparison cannot isolate their individual effects.

On the same 60 greedy development seeds, F8 R17 won 31 games and F7 R363 won 30. Both won 22 and lost 21. F8 gained nine wins and lost eight. The net gain of one game gives little evidence that the training improvement transfers to greedy play.

## Next checks

Keep arm C unchanged. Track the 60 fixed seeds every 20 rounds and compare a full 50-round window with F7 R314–363. Report win rate alongside elapsed time and sample usage. Before changing the gradient norm limit, check whether the frequent clipping persists and test it separately.
