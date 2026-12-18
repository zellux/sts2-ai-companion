# F5 R1757 at Ascensions 0–3

The frozen Ironclad policy won 42 of 128 runs at A0 and 40 at A3. Progress through the first two acts declined across the panel. At A0, 100 runs reached Act 3 and 42 won. At A3, 87 reached Act 3 and 40 won. These survivors differ, so the conditional win rates cannot establish better late-game play at A3.

| Ascension | Cleared Act 1 | Cleared Act 2 | Full wins | Win rate | Wilson 95% CI | Paired change vs A0 in pp [95% CI] | Step limits |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 96.1% | 78.1% | 42/128 | 32.81% | 25.3%–41.3% | Reference | 0 |
| A1 | 91.4% | 71.1% | 46/128 | 35.94% | 28.1%–44.5% | +3.1 [-6.25, +12.5] | 1 |
| A2 | 90.6% | 68.8% | 45/128 | 35.16% | 27.4%–43.8% | +2.3 [-7.8, +11.7] | 1 |
| A3 | 88.3% | 68.0% | 40/128 | 31.25% | 23.9%–39.7% | -1.6 [-11.7, +8.6] | 0 |

All rates use 128 starts per level. Each paired interval resamples the 128 seed differences 10,000 times with RNG seed 42. All three intervals include zero. The panel cannot resolve small changes in victory rate or establish equivalence. A shared seed can produce different encounters and decisions at different ascensions.

## Protocol and checks

On 18 December 2026 we used the local sts2-0.111.0 simulator, Overgrowth start, CPU inference and one thread per worker. The same five-head F5 checkpoint chose the highest-probability legal action throughout all three acts. We used no additional search, retraining or live UI. The [run data](f5_r1757_ascension.json) include hashes and outcomes for F5ASC0 through F5ASC127. The simulator confirmed the requested ascension on every reset. Starting HP was 80 at A0–A1 and 64 at A2–A3. A separate single-worker replay of F5ASC0 reproduced all four outcomes and step counts.

F5ASC40 hit the 2,500-step limit at both A1 and A2. Replay showed alternating selection and deselection on floor 28. Both count as non-wins. We kept the first 40 completed seed panels and resumed at offset 40 after adding explicit step-limit reporting. No seed was replaced.

The last 50 training rounds (R1708–R1757, local `f5_training_rounds.csv`) recorded 9,337 wins in 25,600 A0 runs (36.47%) across evolving weights. The paired baseline above uses a single frozen checkpoint on fresh seeds.

## Reproduction

Set SPIRE_COACH_F5 to the local tier-1757.pt path and use the matching release bridge. From the repository root run

```sh
.venv/bin/python python/check_f5_ascension.py --workers 10 --seeds 128 > target/f5asc-all.jsonl
.venv/bin/python python/check_f5_ascension.py --summarize target/f5asc-all.jsonl --seeds 128
```

The summary command returns the estimates and per-run results. The archived report also includes the local checkpoint and bridge identifiers.
