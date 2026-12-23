# F11 A10 bottleneck probe

Offline diagnostics for the [R166 note](../../../../docs/training-notes/2026-12-22-f11-r166-a10-bottleneck.md).
[engine.patch](engine.patch) adds `run_set_hp` and `run_bosses` to a separate copy of the
simulator. Never use that build for training. Copy `src`, `Cargo.*` and
`third_party/spireborn` elsewhere, apply the patch with `patch -p1`, build with
`cargo build --release --locked`, and place `combat-bridge` in `target/f11_a10_probe/`.
The scripts need `0.pt` and `policy/145.pt` under `target/f11_eval`.

Run from the repository root, one shard of 16 starts per process:

```sh
seq 0 59 | xargs -P 12 -I{} .venv/bin/python experiments/terminal_10m/f11_mix/a10_probe/probe.py {}
seq 100 136 | xargs -P 6 -I{} .venv/bin/python experiments/terminal_10m/f11_mix/a10_probe/search.py {}
seq 100 128 | xargs -P 6 -I{} .venv/bin/python experiments/terminal_10m/f11_mix/a10_probe/cards.py {}
```

[results.json](results.json) holds aggregates with 95% percentile bootstrap intervals
over starts. Per-seed output stays under target.
