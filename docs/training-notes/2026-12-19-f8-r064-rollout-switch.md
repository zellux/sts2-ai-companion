# F8 R64 · Production collection reached 5,559 decisions per second

- Recorded 2026-12-19 13:14:53 −08:00 during R65 collection.
- Evidence covers F8 arm C R58–62 inclusive at 4 × 8 and R63–64 inclusive at 8 × 16, 512 games per round.
- F8 arm C started from F7 v3 R363. The worker change resumed F8 R62 at F6HUD325120 with AdamW state and learning rate 4.5646645e-6.

## Observations

The local launcher changed only to `--rollout-procs 8 --engines-per-proc 16`. The host showed eight groups of sixteen engines. Checkpoint history and settings matched across the restart. [Production timings](../../experiments/it16_f8/r064_switch.json) include two completed rounds with 409,381 checked decisions, zero input errors, zero truncations and no early stops. Sampled available host RAM stayed at or above 4,492 MiB.

| Mean per timed round | R58–62 | R63–64 |
|---|---:|---:|
| Collection seconds | 66.43 | 36.82 |
| Update seconds | 54.56 | 54.35 |
| Total seconds | 122.72 | 92.80 |
| Collection decisions/s | 3,063 | 5,559 |

## Interpretation

The 81.5% increase in collection throughput is close to the [frozen R40 estimate](2026-12-19-f8-r056-rollout.md). Timed rounds per hour rose 32.2%. The timers exclude restart and publication gaps. Different batch shapes change action draws. Two rounds cannot establish a sustained speedup or a win-rate effect.

## Next checks

Keep the new pool and compare longer windows with matched sample usage. Updates now take 59% of timed rounds. Profile KL checks separately from backward passes without running another GPU optimizer concurrently.
