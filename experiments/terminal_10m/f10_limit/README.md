# F10 R400 zero-shot ascension panel

Freeze the exact v5 deployment export of the F11 parent (source SHA-256
06ceeffcaab45f36f4533f681f992f216878201e601da24effc8aa3314dc04cc,
absolute update 1200). Run from the repository root with the local model installed.

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/terminal_10m/f10_limit/run.py
.venv/bin/python experiments/terminal_10m/f10_limit/verify.py > target/f10_limit/verified.json
```

Restart the first command to reuse completed shards. Optionally run watch.py while
the runner is in tmux session f10-limit to update the existing local reader.
The per-seed records and model stay under target. Only export verified aggregates.

Ironclad, Overgrowth, potion swaps, CPU FP32, X43ASC000000 through X43ASC000999
at each A0–A10, with 2,500 decisions per run. Count truncations as non-wins.
The F8.5 historical comparison used the same starts but an older simulator.
The F10 comparison shares a greedy prefix through the first Act 3 boss entry.
Restore both the simulator and visible history. At both A10 bosses, and the sole
final boss elsewhere, use the top two actions when p1 < .9 and p2 > .0001.
Look ahead eight actions in four paired worlds, scoring fight survival at exits
and the victory head at the horizon, plus .02 times the action prior.
This is a fixed-budget search baseline. The 95% percentile intervals resample
seed pairs 50,000 times per level without multiple-comparison adjustment.
