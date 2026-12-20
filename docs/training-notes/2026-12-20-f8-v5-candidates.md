# F8 v5 R0 · Full-belt actions and macro candidate coverage

2026-12-20 12:01 PST (UTC−08:00). Before the first v5 update, with v4 R100 still the intended parent. Diagnostic checkpoint F8 v4 R40. Code revision 6e3cb3e. No trained v5 performance measurement.

## Observations

- Mac CPU FP32 greedy, 64 Ironclad A0 Overgrowth seeds V4IMPACT000000 through V4IMPACT000063 in four groups of 16. The bridge listed swaps. Removing its appended swaps before encoding and stepping the old policy preserved the original action indices. Of 7,365 multi-option macro decisions, the union of candidate fields missing in v4 covered 1,921. Individual categories overlap. Counts include repeated decisions on the same screen.
- 1,250 decisions had a skipped potion candidate. For 815, a claim already supplied the potion identity. In 435 there was no claim. Of those, 419 could gain a legal exchange in 54 runs. Another 207 shop decisions in 52 runs offered exchanges. At least one of these actions was available in 59 distinct runs. Shop exchanges were absent from the old candidate list and do not by themselves count as missing fields on existing actions.
- There were 629 multi-option event decisions with a missing event flag. Existing structured offers survived. Scroll Boxes was offered in four runs and chosen in none. Forced selection on SBOX0005 confirms two three-card groups. The original card identities in regular single-card rewards survived.
- [Candidate regressions](../../python/sts2_rl/terminal_10m/test_v5_candidates.py) reproduce both reward and shop exchanges on V4IMPACT000045, verify the remaining inventory, shop price, button order, and bundle contents. Mac ran 124 tests with two skips and no failures. Eight v5 tests also passed on the 4090 host before launch.
- [The v5 encoder](../../python/sts2_rl/terminal_10m/visible_v5.py) uses new columns for skipped potion IDs. An abandoned variant fed skips through the take/use embedding, moving skip probability from about 4% to nearly 100% on V4SANITY00010 step 315. With separate columns, the largest absolute probability change across 564 steps versus the old model returned to 0.08964 on this diagnostic trajectory.
- The [packed rollout](../../python/sts2_rl/terminal_10m/rollout_pool.py) check used migrated v4 R40, no optimization, seed 319, two workers with six engines each and V4IMPACT000036 through V4IMPACT000053. Of 7,575 decisions across 18 sampled runs, 164 allowed an exchange, 58 exchanges occurred in 14 runs, and none of the runs truncated. Recomputed log probabilities differed by at most 0.00000215 on exchange screens including worker refills.

## Interpretation and next checks

Full belts combine frequent information loss with an actual action restriction. This evidence does not establish a win-rate gain or optimal exchange frequency. Check real R100 continuation for overbuying at shops, useful swaps, and learning in the formerly empty columns. The first v5 run includes the action-space change. Its result cannot attribute improvement to input changes alone.
