# Retired printed-input experiments

[F6](f6.md), [F7](f7.md) and [F8](f8.md) describe the historical series with history features, auxiliary damage targets and printed inputs. The migrations through F10 in this directory use that series' tensor shapes. For current visible-state checkpoints, use the top-level Python package and [current F6 notes](../f6.md).

From a full clone with the simulator and Python environment installed, run the following once in the repository root. The script reads merged commit `bafe08e` for the matching bridge and dependencies, copies the modules in this folder over that snapshot and links the existing simulator and environment. It leaves any previous output directory untouched.

```sh
python3 experiments/terminal_10m/legacy_printed/materialize.py
cd target/legacy_printed
cargo build --release --locked
PYTHONPATH=python .venv/bin/python -m unittest sts2_rl.terminal_10m.test_f8
```

Run the commands from the historical notes inside that directory. Supply any private card catalog, game pack or model checkpoint separately. Keep generated runs there to avoid mixing unrelated checkpoint formats.
