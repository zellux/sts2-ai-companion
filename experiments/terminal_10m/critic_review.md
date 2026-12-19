# Can the Critic rescue rejected plans?

**Keep 22 previously replicated plans for review. No new plan earned promotion.** A third-act route that looked better in a 24-world retest broke even in 96 fresh pairs. This is a diagnostic on the [multi-step corpus](multi_search.md), with no training or change to its splits.

## Blind screen

Use frozen F6 R87 with the same migrated v2 inputs. Replay the 1,307 training-side tasks (55 prior candidates, 1,252 controls). Do not use dev or test. In eight fresh common worlds per root, follow both strategies to their first different decision. Score each immediate successor with all five sigmoid value heads. Rank by the mean difference in the final Victory head, plan minus greedy. Equal paths contribute zero. Exclude roots with no divergence or a divergent pair that hits an outcome boundary before both successor values are available. This can underrepresent lethal plays.

Require a positive mean and a strict plan advantage in at least six of eight worlds. Deterministic decisions can repeat across worlds. This is a consistency filter, not a significance test.

| Panel | Roots | Scorable | Positive mean | Stable prior candidates | Stable controls |
|---|---:|---:|---:|---:|---:|
| Turn | 842 | 671 | 263 | 21 | 230 |
| Next round | 261 | 251 | 97 | 0 | 83 |
| Route | 204 | 203 | 68 | 1 | 32 |
| Total | 1,307 | 1,125 | 428 | 22 | 345 |

Only 22 of 54 scorable prior candidates passed. One of the 55 was unscorable. Do not remove the others solely because the Critic disagrees. The immediate successor estimate assumes policy continuation. The recorded plan can change later moves too.

## Examples and checks

- QMS1TRAIN44 step 313. After a shared opening, greedy preferred Offering+ and the proposal ended the turn (policy probability 0.43%). The Victory estimate rose by 5.33 percentage points. In the original 24 replication worlds both won all fights with the same aggregate potion count. The plan saved 5.83 HP on average. This does not measure final victory.
- QMS1TRAIN164 step 304. A predicted 11.32-point advantage for Inferno+ over Peck produced identical aggregate combat wins, HP and potions in 24 new worlds.
- Retest the ten highest stable controls per panel in 24 fresh paired worlds against greedy and the same first move followed by greedy. Use the original replication rule. None of the twenty combat plans and one of ten map plans passed. This selected sample cannot estimate the overall accuracy of the Critic.

Two third-act plans received a further 96 new paired worlds. Both share their opening with greedy. These results count final victories. The decision names describe the first divergence. Effects apply to the complete continuation.

| Seed and step | Greedy → proposal | Predicted gain | Greedy vs plan / 24 | Greedy vs plan / 96 | Rescued / lost |
|---|---|---:|---:|---:|---:|
| QMS1TRAIN119 · 333 | Monster → Elite | +2.00 pp | 20 vs 23 | 71 vs 71 | 17 / 17 |
| QMS1TRAIN148 · 382 | Unknown → Rest Site | +10.30 pp | 20 vs 14 | 74 vs 65 | 11 / 20 |

The [52-case list](critic_review.json) contains the 22 prior plans and 30 retested controls. The source field distinguishes these groups. The passed24 flag covers only the 24-world check. The confirmations section records later paired outcomes as greedy bit then plan bit. Each totals24 array lists greedy, first-only and plan totals for wins, surviving HP and remaining potions. Probability is the mean policy probability of the proposed move where the strategies differ. The example action pair is the most frequent pair. Step identifies the root in its seed, not necessarily the divergence.

## Reproduce

Use the frozen corpus and original per-seed shards. Local scores use world offsets 1000–1007, retests 1008–1031 and confirmations 1032–1127 relative to each root. The initial screen checked 112,261 decisions, the shortlist retest 97,033 and the longer follow-up 48,205. No guard errors were reported.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=target/multi_v1
w=target/v3weights/tier-087.pt
o=target/critic_v1
.venv/bin/python -m sts2_rl.terminal_10m.critic_cases "$d" "$w" "$o"
.venv/bin/python -m sts2_rl.terminal_10m.critic_review "$d" "$o" "$w"
.venv/bin/python -m sts2_rl.terminal_10m.critic_review "$d" "$o" "$w" --confirm QMS1TRAIN119:333 QMS1TRAIN148:382
.venv/bin/python -m sts2_rl.terminal_10m.critic_report "$d" "$o"
```
