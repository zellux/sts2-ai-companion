# F11 R35 · A0 elite routing after mixed training

2026-12-22 17:40 UTC−08:00. Compare F11 R0 (migrated F10 R400)
and R35. Training windows R1–10 and R26–35 inclusive use distinct seeds.
[Aggregate counts](elite_results.json) include normal and exploration traffic.

## Method

Run [elite_training.py](elite_training.py) from the training output directory
and save its aggregate stdout as target/f11_route/windows.json. Use the locked
R0 and R35 weights, then run [elite_probe.py](elite_probe.py) with PYTHONPATH=python
from the repository root and [elite_summary.py](elite_summary.py) to verify
the baseline against all 128 R0 fixed outcomes. The A0 panel uses F11FIX000000
through F11FIX000127, greedy CPU inference, potion swaps and no search.
All three arms use the same batches of 16. Reject truncations or input errors.

At a map fork score both checkpoints on the same observation. Direct means
an elite node and a non-elite alternative are both available. For proximity,
the proposed node counts as distance zero if elite. Otherwise use the nearest
elite up to four edges beyond that node, treating anything farther as tied.
Compare on both policies' natural trajectories separately. The intervention
uses R35 everywhere except where the two selected nodes have different elite
distances, in which case it takes R0's node. Switching nodes can change the
whole route and subsequent randomness. Report paired percentile intervals by
resampling 128 seeds 20,000 times (seed 35), keeping each run's decisions together.

## Observations

A0 training wins rose from 277/348 to 292/342. Normal traffic changed from
221/266 to 231/273 and exploration from 56/82 to 61/69. Fixed A0 wins rose
from 102 to 109 (10 gains, 3 losses). Act 1 elite fights increased from 202
to 207 but full runs fell from 474 to 469 fights. On R35 trajectories R0 chose
313/460 immediate elite options and R35 chose 299/460. On R0 trajectories
the same comparison was 306 versus 294 of 448. Restoring R0 distance choices
at 24 decisions raised fights to 482 and produced 107 wins.

## Interpretation and next check

The early improvement does not support more aggressive elite routing.
Only four outcomes differed under the intervention. The win-rate interval
includes zero. Mixed training cannot isolate A1. Repeat at later checkpoints
on fresh starts before considering a matched training ablation without A1.
