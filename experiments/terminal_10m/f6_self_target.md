# F6 self-target encoding audit

**Keep the existing F6 input mapping for deployed weights.** A direct spelling correction changed the highest-probability action on 44 of 2,180 affected multi-choice simulator decisions. A migration that initialized two projection columns from the old unknown columns preserved the existing policy to floating-point precision.

## Where the information goes

The [Stage 2 vocabulary](../../python/sts2_rl/stage2/protocol.py) introduced `Self_` at index 2 in commit `83c32e8`. The [7E contract](../../contracts/stage7e_protocol.json) inherited that spelling. [RunEncoder](../../python/sts2_rl/terminal_10m/observation.py) loads this contract for F6.

| Source | Defend target type | Encoded index |
| --- | --- | ---: |
| [Mac exporter](../../mod/SpireCoach/Exporter.cs), C# enum string | `Self` | 0 |
| [Simulator bridge](../../src/main.rs), Rust enum debug string | `Myself` | 0 |
| Reserved vocabulary entry | `Self_` | 2 |

Both [Python](../../python/sts2_rl/stage2/encoder.py) and [Rust](../../src/features.rs) use exact lookups with a fallback to index 0. The affected fields are the hand and action target-type one-hots, including card choices. Card identity, block preview, legality and actual targeting remain available separately. The explicit `None` category already has its own index 1. This explains how a parity test comparing two identical unknown encodings can pass.

A one-card reset for each of the 85 entries returned by the Ironclad catalog found **45 self-directed kinds** (26 skills and 19 powers), 32 single-enemy, seven all-enemy and one random-enemy kind. Thus the unknown bit can be a useful proxy for self in this sample. The catalog probe covers opening hands with no relics. Generated, borrowed and dynamically retargeted cards can differ.

## Fixed-state comparisons

The [probe](f6_self_target.py) runs F6 update 118 on CPU. It restores the saved input tensors from three completed segments of one [Mac run](f6-live-audit.md) and separately follows the original greedy policy on the first 12 dev seeds. Each comparison moves only confirmed self rows from index 0 to index 2, keeping all IDs, other features and candidate order fixed. The changed policy never controls the trajectory. These results measure sensitivity, with no inference about win rate.

| Metric | Mac recordings | Simulator |
| --- | ---: | ---: |
| Combat states | 41 | 2,911 |
| States with a self row | 33 | 2,232 |
| Self hand rows | 53 / 152 | 3,612 / 12,201 |
| Self action rows | 42 / 246 | 2,887 / 21,591 |
| Affected states with multiple actions | 30 | 2,180 |
| Different first choice after remapping alone | 0 | 44 |
| Switched into or out of playing Defend | 0 | 17 |
| Mean policy total variation after remapping alone | 0.49% | 1.78% |
| Maximum policy total variation after remapping alone | 11.74% | 91.90% |
| Different first choice after remapping and migrating | 0 | 0 |

Total variation is half the sum of absolute probability differences across actions, measured on affected multi-choice states. All 44 simulator changes altered at least one of action type, card or potion kind, or enemy target. The largest shift changed Havoc to Bash. Havoc fell from 99.98% to 8.08%. In the largest Mac shift, Inflame stayed first but fell from 96.42% to 84.68%. The 53 Mac self hand rows were 49 Defends and four Inflames. Recomputed original probabilities agreed with the saved Mac probabilities within 2.54 × 10⁻⁷ on affected states.

## Compatible migration proposal

1. Version the target mapping in the protocol and checkpoint metadata. Keep old behavior for legacy weights. Canonicalize only `Self`, `Myself` and `Self_` to the existing index 2 in the new version. Leave `None` and unknown values distinct. Keep the vocabulary width fixed because the encoder derives offsets from its length. Test the Python and Rust encoders against the expected index, including a genuinely unknown control.
2. For an F6 warm start, copy the unknown column into the self column of each [input projection](../../python/sts2_rl/terminal_10m/model.py). In this contract the zero-based hand columns are 20 → 22 and action columns are 33 → 35. The first linear layer then sees the same contribution from a self row. The probe performed this migration only on an in-memory copy. Maximum absolute differences across action probabilities and the final sigmoid value were zero on the Mac sample and 4.992 × 10⁻⁷ on dev.
3. Before rollout, check for historical inputs that already used index 2, then validate a paired full-run evaluation. Copying the column overwrites any earlier learning at that index. Resuming training also requires an explicit optimizer-state migration or a fresh optimizer. The inference comparison does not establish equivalent future updates.

## Independent checkpoint review

A second CPU replay of the 41 Mac states confirmed zero maximum change in action probabilities and final value on all 33 affected states after the in-memory migration. At AdamW step 77,977 in update 118, the first and second moment buffers were zero for both destination columns and nonzero for both source columns. Copying only model parameters would leave the new columns with different update histories. Before resuming, explicitly migrate both moment buffers or initialize a fresh optimizer and compare paired runs. This review did not repeat the simulator sample or measure win rate.

## Reproduction

Run from the repository root with the release bridge built. Omitting the three local log paths runs only the catalog and simulation checks.

```sh
PYTHONPATH=python .venv/bin/python experiments/terminal_10m/f6_self_target.py \
  target/live-audit/tier-118.pt target/live-audit/combat2.jsonl \
  target/live-audit/relics.jsonl target/live-audit/camp.jsonl --dev 12
```

The local checkpoint SHA-256 was `3cf2096ca62afe1b1ce34d27311f0505ce7f5782514be37f21461d576a54c241`. The probe used the bridge at `5554e91` and local Spireborn at `4fccb0e`. Logs and weights stay outside Git.
