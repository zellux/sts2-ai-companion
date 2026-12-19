# Terminal input coverage and F6 resume

## Evidence and scope

The first 157 local F6 batch summaries contain 80,384 runs and 31,791,532 decisions. They include 20,521,109 combat, 764,941 shop, 772,670 event and 1,653 bundle decisions. The summaries retain phase counts and seeds but omit candidate lists, hands and powers. They cannot establish exact historical entity frequencies.

For a separate sample, the legacy F6 update 140 policy sampled actions on F6HUD71680 through F6HUD71711 with 16 FullRunEnv workers, CPU float32, two Torch threads and torch.manual_seed(42) immediately before collection. These are training seeds from the next batch. The sampler ran through full episodes with the pre-Eternal bridge. The resulting trajectories can differ from the training run. See [per-name decision counts](coverage.json). Each category counts a decision once, including cards in the deck and piles. Categories overlap.

| Legacy issue | Affected decisions | Denominator |
|---|---:|---:|
| Missing card ID | 3,442 | 12,920 |
| TheBomb in visible inputs | 11 | 12,920 |
| PotionShapedRock | 303 | 12,920 |
| PrepTime or Stratagem power | 44 | 8,399 combat |
| Myself in hand or choices | 6,473 | 8,399 combat |
| Myself in hand | 6,458 | 8,399 combat |
| Legal play targeting self | 5,059 | 8,399 combat |
| Special card skip labeled other | 26 | 12,920 |

Peck (1,276), SpoilsMap (716) and Debt (509) were the most frequent missing card identities. Persistent deck entries produce repeated exposures. The counts do not measure purchases or mistakes.

## Registry and fields

| Engine registry | Kinds | Without dedicated legacy identity | V2 |
|---|---:|---:|---|
| Card | 559 | 397 | Appended IDs and deck/pile bins |
| Relic | 302 | 0 | Existing IDs |
| Potion | 64 | 16 | Appended IDs |
| Monster | 110 | 0 | F6 engine IDs |
| Power | 245 | 132 | Separate player and enemy amounts plus the old clipped aggregate |
| Event | 60 | 60 | Dedicated action flags alongside the historical signed hashes |

The engine registry covers all characters. Counts exclude padding and stale protocol entries. TheBomb is 544 and DefendIronclad remains 31. Self and Myself select Self_ in hand, play and choose_pick. AnyPlayer has a dedicated flag while retaining the old fallback value. Eternal was missing from the bridge. Previously unrecognized strikes have a separate flag to avoid applying the learned strike vector at migration.

The enum check also covers six card types, six targets, seven keywords, 15 intent variants, nine prompts, nine map point types, eight rest choices, three relic statuses and 22 run actions. IntentType.Unknown is the engine's explicit unknown, Unassigned is a map construction sentinel, Combat uses the nested decision and DiscardPotion is used to construct optional swaps. Combat has its own run indicator. The audit checks boss, phase, room, action, reward and selection mappings on observed states. No unresolved names remained in this sample after accounting for dedicated extensions. This is a name and field audit, not proof of complete game semantics.

Special skips match the claim by reward index. Bundle contents, alternatives, skipped potions and optional swaps use signed hashes, which may collide. Event option text and tags remain hashed. A future engine update can still introduce new fallback values. The live exporter now strips only a trailing Power suffix (FreePowerPower becomes FreePower) and emits a monster ID. This checkout's Mac consumer loads F5. It does not implement F6 relic display or persistent combat instance tracking. Its bundle menu omits card contents. The C# changes require game-side verification.

## Migration and verification

Use checkpoint.load_weights for evaluation and checkpoint.load for AdamW resume. RunEncoder(f6=True) and the Mac F5 adapter use v2. RunEncoder(f6=True, inputs_v2=False) reproduces the old layout. Historical F5 training, P0 and frozen teachers keep their original layouts. Ship both stage7e_protocol.json and terminal_inputs_v2.json. Raw load_state_dict bypasses migration.

Migration operates in memory. New saves record input_version 2. The legacy card embedding size identifies old weights. The loader copies columns 20 to 22 and 33 to 35 in the hand and action projections, including AdamW first and second moments and AMSGrad maxima when present. New card and potion rows inherit Unknown, as do new deck and pile columns. Other appended inputs start with zero weights and moments. Embedding columns move intact after numeric features. This assumes the original single AdamW group in named parameter order and legacy self examples encoded as Unknown. Existing v2 weights are left alone. AdamW step counters are preserved. Shared historical gradients cannot be separated retroactively.

On update 140, CPU float32 batches of 64 gave zero changed argmax actions over 12,920 states, maximum absolute probability difference 8.762e-6 and maximum absolute five-head value logit difference 4.188e-6 (rounded up). Wider projections change floating-point accumulation. The copied moments matched exactly. A disposable CPU AdamW step on the real state with fused execution disabled reached step 94,943 with finite parameters and updated column 22. No checkpoint was written. Update 118 weights and a CUDA resume were unavailable.

Five-head model size increases from 10,399,878 to 10,796,870 parameters. Wider pile and action tensors also increase rollout memory and transfer cost. Measure throughput and memory before a long run. Use a separate run directory with a consistent copy of state.json and its referenced checkpoint, updating the copied path. Resume using the same settings and device type. Keep the original run and its binary untouched. Fine-tuning is needed to specialize the new identities. No from-scratch restart is required.

## Repeat the checks

Run from the repository root with the matching engine revision. Supply one raw run state per JSONL line, captured before RunEncoder.encode, for the frequency audit.

```sh
export PYTHONPATH=python
CARGO_TARGET_DIR=target/coverage-build cargo build --release --locked
registry=$(find target/coverage-build/release/build -path '*/out/content/cards.rs' -print -quit)
.venv/bin/python -m sts2_rl.terminal_10m.input_catalog "$(dirname "$registry")"
.venv/bin/python -m sts2_rl.terminal_10m.audit_inputs < states.jsonl
.venv/bin/python -m unittest discover -s python/sts2_rl/terminal_10m -t python
.venv/bin/python -m unittest test_live_coach test_coach_decision test_coach_run
```
