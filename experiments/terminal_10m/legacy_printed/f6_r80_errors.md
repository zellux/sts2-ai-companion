# F6 R80 damage and lethal audit

The [fixed probe protocol](f6.md) fits four independent ridge regressions on frozen pre-action tokens. F6 has no trainable effect head. This measures linear decodability on synthetic no-relic fights, with 1,432 fit actions and 712 held-out actions across 64 fights. It does not measure policy decisions or live plugin errors. Checkpoint SHA-256 `a2ac661d4f917fe63491d47609e50c837cff66bdcb435866929c1df00748e285`.

| Readout | Net HP loss MAE | Block absorbed MAE | Event count MAE | Lethal Brier |
|---|---:|---:|---:|---:|
| Card and upgrade | 4.632 | 0.258 | 0.121 | 0.0966 |
| R0 final | 4.522 | 0.366 | 0.168 | 0.0511 |
| R80 final | 4.482 | 0.360 | 0.176 | 0.0464 |
| R80 first block | 3.994 | 0.355 | 0.164 | 0.0438 |

The CPU replay reproduced all four R80 final scores within 0.00001. For the additional slices, retain target HP before the attack in f6_probe.collect and group final predictions by encounter, damage event count and remaining HP. Multiple events may include triggers. Rows within fights are correlated and slices overlap.

| R80 final slice | Actions | HP MAE | Absolute error at least 5 HP |
|---|---:|---:|---:|
| All | 712 | 4.48 | 209 |
| Outside Vantom | 434 | 2.87 | 62 |
| Vantom | 278 | 6.99 | 147 |
| Multiple events outside Vantom | 92 | 3.62 | 21 |
| Multiple events against Vantom | 69 | 11.11 | 56 |
| Target has block | 25 | 3.44 | 6 |

Multi-event HP MAE fell from 7.51 to 6.83 since initialization. Repeated card kinds rose from 4.55 to 4.68. On blocked targets, actual mean absorption was 4.40 and mean raw prediction was 0.48 (MAE 3.95). The small slice warrants a controlled follow-up.

At an illustrative lethal threshold of 0.5, 50 of 77 kills were detected with 11 false positives. Multi-event attacks accounted for 4 true positives, 9 misses and 7 false positives. Six of 15 attacks leaving 1–3 HP were flagged lethal. These are exploratory counts.

- Seed 20058, Nibbits. Twin Strike against 11 HP removed 10. The probe predicted 6.20 HP loss and a lethal score of 0.797. The independent regressions can disagree.
- Seed 20049, Vantom. Thrash+ removed all 40 remaining HP. The probe predicted 27.40 and scored lethal at 0.22.
