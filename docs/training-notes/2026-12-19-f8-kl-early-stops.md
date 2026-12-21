# F8 R17 · Why PPO hit the KL limit more often as value loss settled

- **Recorded** 2026-12-19 11:42:05 −08:00 (original commit time, during R18 collection).
- **Evidence** F5 R3–102, R601–700 and R1701–1800, F6 R161–210, F7 v3 R314–363 and F8 R1–9. The analysis stops at R9.
- **Lineage** F8 arm C started from F7 v3 R363.

## Observations

The round-to-round variation in value loss fell by 82% from early F5 to late F7. Over the same comparison, the share of rounds that stopped updating early rose from 31% to 84%. Each round collected 512 games. F5's first two rounds trained only the critic, so the comparison starts at R3.

| Rounds | Early stops | Decisions used | Mean value loss | Value loss SD | Mean gradient norm before clipping |
|---|---:|---:|---:|---:|---:|
| F5 R3–102 | 31/100 | 82.68% | 0.429 | 0.02423 | 1.59 |
| F5 R601–700 | 57/100 | 68.89% | 0.499 | 0.00827 | 2.92 |
| F5 R1701–1800 | 89/100 | 42.81% | 0.535 | 0.00597 | 3.56 |
| F6 R161–210 | 38/50 | 57.00% | 0.540 | 0.00460 | 3.62 |
| F7 R314–363 | 42/50 | 47.07% | 0.543 | 0.00435 | 3.92 |
| F8 R1–9 | 1/9 | 97.17% | 0.547 | 0.00500 | 2.88 |

The [window totals](../../experiments/it16_f8/kl_windows.json) divide decisions used in gradient updates by all decisions collected. The standard deviation describes variation across round means. The mean loss itself rose. Early stops became common during F5 and fluctuated thereafter.

## Interpretation

The [PPO update](../../python/sts2_rl/terminal_10m/learning.py) averages binary cross-entropy across five value heads on fresh trajectories. The KL check compares the old and current action distributions on the same probe states within a round. It sums over all legal actions and averages across states. At KL(old || current) of 0.01 or higher, PPO keeps completed steps and skips the remaining minibatches. The next round starts with a new reference policy.

A stable average prediction error places no bound on that distribution shift. PPO standardizes the combined advantage, so scaling down every advantage by the same factor can leave the policy training signal unchanged. Both losses also update the shared Transformer. The rise in pre-clip gradient norms alone cannot tell us how far AdamW moved the policy.

## What changed at the F8 handoff

[Iteration 16](../tutorial-rl-from-scratch.md#iteration-16--f8-arm-c-adaptive-ppo-learning-rate) kept the KL threshold and checked every 4,096 decisions. Minibatches grew from 128 to 256, probes from 512 to 2,048 states, and the fixed 5e-6 learning rate gave way to an adaptive rate starting at 4e-6. In the first 4,608 games, only R8 stopped early. More than 99% of gradient norms still exceeded the clipping threshold in every round.

## Next checks

The initial gain in sample usage leaves three questions open. Which setting mattered most? Did the extra samples improve wins per hour? How much policy drift came from the critic? Replay a frozen rollout from the same optimizer state, varying one setting at a time. Compare actor-only, critic-only and joint updates on identical probes, split by combat and macro decisions. Confirm any training benefit on fresh runs.
