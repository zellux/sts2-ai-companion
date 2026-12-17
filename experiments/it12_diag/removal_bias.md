# Iteration 12 diagnostic · Removing a reward can leave the learned bias intact

A policy trained with a hand-written reward can keep that preference after the reward disappears. If the policy also controls which alternatives search evaluates, future training may never generate evidence that challenges the preference. **Audit search coverage when retiring a reward.** Treat the old policy's confidence as a prediction to test.

## How the preference persisted

- [Stage 7E](../../python/sts2_rl/stage7_opt/train_7e_macro.py) assigned +0.10 to removing a Strike and −0.06 to removing a Defend while a Strike remained. [Stage 7F](../../python/sts2_rl/stage7_opt/train_7f_macro.py) used +0.14 and −0.06 for completed removals. It-10 inherited this environment through Stage 7G.
- It-11 and It-12 used search distillation without those explicit bonuses. They inherited weights and [features distinguishing the two removals](../../python/sts2_rl/stage7_opt/protocol_7e.py). [Macro search](../../python/sts2_rl/optim/it11_macro_search.py) skips high-confidence decisions and considers up to three high-probability action instances, filtering probabilities at or below 0.0001 except for the reference action. Several copies of one card can occupy every slot. The policy then receives an imitation target drawn from this restricted set.
- In the 3,000-run It-12 search collection (S12SA, code at 9386c33), 1,479 logged network-controlled Act 1 removal decisions offered both Strike and Defend. In 1,471 the three candidates were all Strikes. In 1,305 of those, all three mean scores were identical. **Zero** compared a Strike with a Defend. This denominator excludes skipped searches. Matching card names do not guarantee equivalent outcomes.
- On those same observations, median total probability assigned to Strike copies was 78.67% for Stage 7E, 99.64% for It-10, 99.86% for It-11 and 99.81% for It-12 round 1. Zeroing the two explicit removal indicators at inference left It-12 at 99.00%. This establishes persistence. Isolating the original reward's causal effect would require matched retraining with and without it.

## Counterfactual checks

Ironclad A0, It-09 combat and It-12 round 1 macro with swaps enabled. On GUIDECONF0 through GUIDECONF5999, replace only the first Act 1 removal of an unupgraded Strike with an available unupgraded Defend, then resume the same policy. Of 2,835 affected seeds, 323 switched from loss to win and 275 from win to loss. Overall victories rose from 1,391 to 1,439 of 6,000 (+0.80 percentage points). The paired interval is close to zero at its lower bound. GUIDECONF3209 hit the 6,000-step cap in the baseline and lost in the alternative. Excluding it leaves the same net 48 wins. These results do not establish a universal removal order.

On the first 1,400 of those seeds, 659 triggered the intervention. Explicitly comparing both actions with the It-11 rollout policy, 12 shared worlds and a four-floor horizon gave Defend a higher estimated score in 541 cases. Only 107 cleared both override thresholds. This overlapping diagnostic is exploratory. The existing rollout also shuffles weak and regular encounters together, which can distort early-game estimates.

## What to test next

1. Randomly audit decisions across confidence levels. Give each meaningful legal alternative a known chance of evaluation independent of its old rank. Retain instance differences that affect play.
2. Compare alternatives in shared futures. Track inclusion, score differences, accepted overrides and student behavior separately. Compare the resulting policies on fresh paired runs.
3. Check whether the student learns when to change its decision. Avoid replacing the original hand-written preference with its opposite. For strategies requiring several coordinated decisions, also test alternative continuation policies.
