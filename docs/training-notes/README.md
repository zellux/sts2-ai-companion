# Training guidance log

Read from top to bottom. The checkpoint column identifies the latest saved model when the summary was recorded. The evidence column identifies the rounds actually analyzed. F8 arm C continues F7 v3 R363 with a fresh round counter.

| Recorded (UTC−08:00) | Checkpoint | Evidence | Finding |
|---|---|---|---|
| 2026-12-19 11:42:05 | F8 R17 | F5–F7 windows and F8 R1–9 | [Steadier value loss did not prevent frequent KL stops](2026-12-19-f8-kl-early-stops.md) |
| 2026-12-19 11:42:21 | F8 R17 | F7 v3 R347–363 and F8 R1–17 | [More gradient samples per second, one additional fixed-seed win](2026-12-19-f8-r017-sample-usage.md) |
| 2026-12-19 12:45:38 | F8 R50 | F7 v3 R314–363 and F8 C R1–50 | [More samples reached PPO per hour while fewer games finished](2026-12-19-f8-r050-timing.md) |
| 2026-12-19 12:59:29 | F8 R56 | F8 C frozen R40, timed during R55–57 | [Larger inference batches reduced rollout time](2026-12-19-f8-r056-rollout.md) |
| 2026-12-19 13:14:53 | F8 R64 | F8 C R58–62 vs R63–64 | [Production collection reached 5,559 decisions per second](2026-12-19-f8-r064-rollout-switch.md) |
| 2026-12-19 13:16:24 | F8 R65 | F8 C R1–65 and greedy R0/20/40/60 | [Sampled wins stayed near 49%](2026-12-19-f8-r065-trend.md) |
| 2026-12-19 14:28:22 | F8 R112 | F8 C R100–110 bank, R109–110 probe, R110 dev and R103–112 training | [Choice changes varied by decision type](2026-12-19-f8-r112-ppo.md) |
| 2026-12-19 14:41:51 | F8 R120 | F8 C R94–113, R100–110 bank and R109–110 probe | [Testing longer credit assignment for victory](2026-12-19-f8-r120-dual-gae.md) |
| 2026-12-20 11:36:00 | F8 v5 R0 | v4 R40 offline migration, v4 R100 intended parent | [Continue the last v4 checkpoint with corrected public observations](2026-12-20-f8-v5.md) |
| 2026-12-20 12:01:00 | F8 v5 R0 | v4 R40 candidate coverage and v5 packed rollout | [Full-belt actions and macro candidate coverage](2026-12-20-f8-v5-candidates.md) |
