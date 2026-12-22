# F8 v6 · Ancient offer input contract

The [Ambergris audit](ambergris.md) found that v5 exposed Neow's Sacrifice as relic 223 alone. The [v6 encoder](../../python/sts2_rl/terminal_10m/ancient_inputs.py) retains this ID and supplies get_potion Ambergris (50), get_card Guilty (347), one potion and one curse on the same candidate. The model learns the trade's value. No language model, text embedding service or future state is involved.

## Scope

The Ironclad single-player inventory covers 101 relic options across eight ancients. 55 have pickup rules. The other 46 retain their existing representation, including the original relic ID. Continuous and delayed mechanics, detailed potion effects, enchantment types and individual members of multi-card bundles are outside this contract. The locked Orobas control and multiplayer Massive Scroll are excluded.

Reuse the event role embeddings and scalar scales. Counts express offers or limits before skips and modifiers. Curses have their own count. Random identities remain empty. The two additional quantities use offsets 56 and 57 of the v5 action extension on ancient rows only, for potion slots divided by four and card reward screens divided by five. No dimensions, vocabulary indices or parameter shapes change.

## Fork and verification

Use the existing training command with a new output directory, replacing the visible layout flag with `--f8 --v6`. Supply `--initial` pointing to a full F8 v5 checkpoint with adjacent state.json, `--first-offset` equal to its next seed, `--critic-warmup-rounds 0` and matching parent settings. Keep the same arguments on resume. A weights-only evaluation export cannot resume AdamW. The evaluator selects v6 from checkpoint metadata. The legacy live client does not load v6.

The [contract tests](../../python/sts2_rl/terminal_10m/test_ancient_inputs.py) cover the simulator inventory, live action conversion on a simulator state, unchosen invalid offers, packed workers, policy and value parity on unchanged inputs, nonempty optimizer moments and a further update after resume. Ancient predictions may change immediately because the observations change.

On 2026-12-22 UTC−08:00 a temporary CPU training fixture forked a synthetic v5 parent and completed two two-game rounds with a restart between them. The guarded worker checked 105 and 119 decisions with zero errors. This checks the pipeline only. No production training or paired win-rate comparison was performed.
