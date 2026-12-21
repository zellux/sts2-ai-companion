# Numeric card inputs

Run from the repository root with a local v0.111.1 pack and the release bridge.

```sh
python3 docs/refs/export_card_inputs.py "$PACK"
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.card_text target/card_inputs/ironclad.json target/card_inputs/numeric.json
```

For a separate masked-input experiment add `--card-inputs target/card_inputs/numeric.json` to the F6 or F7 training command in a fresh output directory. This option replaces `--printed-attacks`. The config records the file digest. Evaluation and probes restore the table from the checkpoint.

The JSON uses named columns in `fields`, feature scales in `divisors` and two raw numeric rows per simulator kind in `cards` (base, upgraded). Only the model lookup applies scaling. The first 32 columns use the existing damage and block layout. The remaining four encode X cost, the X multiplier and constant for cards played, and conditional block repetitions. The model adds the shared projection to hand, opening hand and combat play tokens.

- Attack count starts at `hits`. Whirlwind uses `hits + energy_x × X`. Cascade uses `play_count_base + play_count_x × X` for cards played. X is unresolved.
- A positive `hits_if_true` or `block_times_if_true` replaces the ordinary count when the indicated condition holds. Spite+ hits three times in total. Direct block defaults to one application. Per-event flags specify other sources of repetition.
- Card text supplies wording for fixed, conditional and X repetitions and targeting. Reviewed simulator definitions supply placeholder values, upgrade changes and rule flags. The compiler handles this specific catalog. It does not resolve combat conditions, parse arbitrary prose or represent all secondary effects. All-zero rows carry no supported effect. No raw game text is needed at inference.
