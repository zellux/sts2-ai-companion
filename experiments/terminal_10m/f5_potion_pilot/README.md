# F5 R1220 early potion pilot on Mac Studio

On the original 256 matched maps, ordinary fights with at least one legal potion action became less likely to include a potion use. Each act and floor counts once per game.

| Act | R960 | R1220 |
|---|---:|---:|
| 1 | 501/607 (82.5%) | 342/643 (53.2%) |
| 2 | 511/652 (78.4%) | 355/699 (50.8%) |
| 3 | 425/526 (80.8%) | 295/637 (46.3%) |

The opportunity set changes with survival and inventory. These rates alone cannot establish a benefit from saving potions.

## Paired smoke test

[All 32 outcomes](pilot.jsonl) use frozen R1220 on FBEHAV20000–20015, Ironclad A0, no search, CPU FP32. Both arms start from each map with Python random.Random seeded by "pilot-" plus the map key. Sample legal actions in bridge order with weighted choices. In the blocked arm, zero the weights of potion actions in Monster combat in acts 1 and 2 only. Elite fights, bosses, passive effects and all of act 3 retain normal behavior. Entry records contain final boss ID, HP, bottle count and inventory.

| Arm | Early hallway potion actions | Final boss reached | Victories |
|---|---:|---:|---:|
| Normal | 48 | 13/16 | 5/16 |
| Blocked | 0 | 14/16 | 7/16 |

This checks that the intervention works. The sample is too small to infer a win rate benefit. A complete ban also differs from selective conservation. Use fresh maps for confirmation and count every start, including early deaths.
