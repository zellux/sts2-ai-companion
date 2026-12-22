# F10 R200 · Neow opening choices

2026-12-22 09:46 UTC−08:00. F10 gamma-one R1–R200, initialized from F9 exploration R800. Fixed A evaluation checkpoints F9 R800, F10 R100 and F10 R200. [Checkpoint hashes and evaluation results](r200.json). The live training cursor is outside this retrospective comparison.

## Observations

All 2,000 QB1FULL seeds matched on the three opening offers. Use only the first three ancient entries per record to exclude later acts. F10 R200 changed 187 picks from F9 R800. On the other 1,813 seeds, wins rose from 1,097 to 1,460. This accounts for 363 of the 418 additional wins. On the changed seeds the raw counts were 102 and 157, with different continuation policies.

| Opening | Offers | F9 R800 | F10 R100 | F10 R200 |
|---|---:|---:|---:|---:|
| Winged Boots | 258 | 222 | 144 | 148 |
| Lava Rock | 121 | 76 | 95 | 104 |
| Small Capsule | 124 | 106 | 111 | 120 |
| Large Capsule | 210 | 210 | 210 | 210 |
| Neow's Sacrifice | 184 | 0 | 0 | 0 |

On the [507 matched Sacrifice offers](../neow_q1.md), none of the three models ranked it first. Mean Sacrifice probabilities from double-precision softmax were 2.29e-5, 3.46e-28 and 1.69e-53 respectively. On the training side, F10 R1–R200 picked Sacrifice on 115 of 2,094 boosted offers and 1 of 8,142 unboosted offers.

## Opening intervention

Force each of the two observed choices on the 187 changed seeds, then use F10 R200 greedy actions with potion swaps in both arms. Use the frozen v5 evaluation runtime with guarded inputs and visible history updates. Separately replay the 16 triples listed in the earlier pilot with each of the three options.

With F10 continuation, the old and new openings each won 157/187. There were 21 gains and 21 losses. The paired change was 0.00 percentage points (95% bootstrap interval −6.95 to +6.95). For the 16 triples Small Capsule won 13, Fishing Rod 15 and Sacrifice 13.

On all 184 fixed A seeds offering Sacrifice, the F10 R200 choice won 142 and forced Sacrifice won 136 (27 gains, 33 losses, −3.26 points, interval −11.41 to +4.89). Both interventions reproduced every original F10 win/loss in their unmodified arms. Intervals resample paired seeds 20,000 times with NumPy seed 42. Two temporary output paths initially overlapped. Replayed missing pairs in a separate directory and checked all seed and choice keys before aggregation.

## Interpretation and next checks

The changed openings show no measured net advantage under F10 continuation. Neither intervention establishes an optimal opening. On NEOWQ2229 the deployed v5 candidate still has only relic ID 223. The [opt-in v6 contract](../ancient_inputs_v6.md) also encodes potion 50 and card 347. Compare v5 and v6 from a matched parent before attributing the preference to omitted inputs.

## Follow-up · All three options on the same 184 seeds

2026-12-22 09:59 UTC−08:00. Same F10 R200 checkpoint and fixed A seeds as above. Replay the one remaining offer on each menu with the same guarded greedy continuation. All 184 additional runs finished. This alternative varies across 14 relics and was defined by exclusion, without an independent strength ranking.

| Forced opening | Victories | Sole winning opening |
|---|---:|---:|
| F10 pick | 142 | 11 |
| Neow's Sacrifice | 136 | 8 |
| Remaining offer | 142 | 5 |

All three won on 96 seeds and lost on 10. Against the remaining offer, Sacrifice gained 21 and lost 27, a difference of −3.26 percentage points (paired 95% bootstrap interval −10.87 to +3.82, same procedure as above). Switching from the F10 pick to the remaining offer gained 24 and lost 24 (−7.61 to +7.61 points). The eight Sacrifice-only wins are retrospective. Identifying them from visible opening information would require independent validation. This comparison does not measure the effect of forcing a known weak relic.

## Replay audit · Equal totals

2026-12-22 10:13 UTC−08:00. F10 R200, same 184 fixed A seeds. Reset three copies per seed, verify equal initial states, recompute the greedy pick from the live menu, identify Sacrifice by kind and derive the remaining index by exclusion. Check that all three immediate successor states differ. Replay in batches of four seed triples in a fresh directory. All 552 opening identities and terminal outcomes matched the previous records. The greedy and remaining arms differed in run length on 182 seeds.

Both won 118, only the greedy pick won 24, only the remaining offer won 24 and both lost 18. On QB1FULL000049 Arcane Scroll lost and Kaleidoscope won. On QB1FULL000325 Lava Rock won and Kaleidoscope lost. Conditional on 48 discordant pairs, independent fair signs would produce an exact split with probability C(48,24)/2^48 = 11.46%. This illustrative probability does not establish equal policy quality.
