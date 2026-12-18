# F5 training progress, failure distribution and compute options

Research notes for the Ironclad A0 report, 17 December 2026. The floor study ends at round 515. The follow-up covers training through round 522. The [aggregate data](f5_analysis.json) preserve the floor histograms, training windows, checkpoint hashes and paired development outcomes.

See the [fresh-map evaluation gap analysis](#does-the-evaluation-gap-imply-overfitting) for greedy versus sampled play at rounds 680 and 750.

See the [round 750 review](#round-750-review) for the completed run, paired greedy evaluation and campfire loop diagnosis.

See the [human player advice audit](f5_player.md) for paired interventions and Boss input coverage.

See the [round 700 plateau review](#plateau-review-through-round-700) for sampled windows and the 512-map greedy comparison.

See the [directed reward preference scan](f5_scan.md) for the round 678 follow-up.

**Main finding.** In rounds 506–515, 57.34% of games cleared at least 47 floors. The median was 47 and the mean was 39.25. Losses to the first two Bosses accounted for 69.5% of that gap. The final Boss was the most frequent loss, yet beating it typically added only one cleared floor. Track victories alongside floors when comparing policies.

## Where runs ended

We pooled 5,120 distinct training seeds across ten rounds of 512 games. All episodes terminated without truncation. These are sampled games from an evolving policy. The [progress tracker](../../python/sts2_rl/terminal_10m/curriculum.py) distinguishes reaching a floor from clearing it. A loss on floor 48 usually leaves 47 floors cleared. Some runs reach floor 50. We classified losses by final act and recorded Boss arrival, allowing for differences in floor numbering.

| Outcome | Games | Share | Mean cleared | Contribution to gap from 47 |
|---|---:|---:|---:|---:|
| Act 1 before Boss | 110 | 2.15% | 9.41 | +0.808 |
| Act 1 Boss | 398 | 7.77% | 16.00 | +2.410 |
| Act 2 before Boss | 344 | 6.72% | 25.65 | +1.435 |
| Act 2 Boss | 1,018 | 19.88% | 32.04 | +2.974 |
| Act 3 before Boss | 317 | 6.19% | 42.22 | +0.296 |
| Act 3 Boss | 2,166 | 42.30% | 47.04 | −0.019 |
| Victory | 767 | 14.98% | 48.05 | −0.157 |

Each contribution is the sum of (47 − cleared floors) for that group divided by 5,120. Together they give 47 − 39.2541. Only 57 games (1.11%) cleared fewer than ten floors. Removing all 110 pre-Boss Act 1 losses raises the mean to 39.91. The concentration of 2,121 runs at exactly 47 also makes the median insensitive to many improvements.

As an illustration, moving half of each of the first two Boss loss groups to 47 clears would add 2.69 floors on average, reaching 41.95. This assumes the rescued games survive all intervening rooms. It is an arithmetic scenario, not an estimate of search effectiveness.

## Training and matched evaluation

F5 uses a shared 10.35M-parameter Transformer for combat and macro actions. Five value heads track Act 1 Boss clearance, Act 2 Boss arrival and clearance, Act 3 Boss arrival, and victory. The [trainer](../../python/sts2_rl/terminal_10m/train_curriculum.py) uses multi-head PPO with a minimum victory weight of 0.25, learning rate 5e-6, discount 0.996, GAE lambda 0.95 and target KL 0.01. Intermediate goals influence optimization, so the policy has more supervision than a single victory bit.

| Training rounds | Act 1 clear | Act 2 clear | Final Boss arrival | Win given arrival | Victory | KL stops |
|---|---:|---:|---:|---:|---:|---:|
| 1–40 | 79.63% | 28.40% | 20.39% | 11.42% | 2.33% | 0/40 |
| 201–240 | 86.90% | 45.65% | 39.03% | 22.43% | 8.75% | 23/40 |
| 301–340 | 88.64% | 53.29% | 46.01% | 25.12% | 11.56% | 12/40 |
| 341–380 | 88.47% | 57.93% | 50.25% | 25.70% | 12.92% | 13/40 |
| 381–420 | 89.62% | 60.69% | 54.04% | 26.78% | 14.47% | 17/40 |
| 421–460 | 90.74% | 62.80% | 56.07% | 26.24% | 14.71% | 23/40 |
| 506–515 | 90.08% | 63.48% | 57.29% | 26.15% | 14.98% | 10/10 |

More games reached the final fight while win rates among arrivals stayed near 25–27%. The composition of survivors changes across checkpoints. These rates alone cannot distinguish combat errors from weak decks or low entry HP. KL stops end the current PPO update early. Check the fraction of planned optimizer steps completed and compare 3e-6 against 5e-6 under equal compute before changing the baseline.

### Development split

All three checkpoints used the same 60 Stage 6 development maps, sampled actions, draws 1–3, 16 workers and a 2,500-step limit. No run truncated.

| Checkpoint | Games | Act 1 clears | Act 2 clears | Final Boss arrivals | Victories | Win given arrival |
|---|---:|---:|---:|---:|---:|---:|
| 380 | 180 | 150 | 102 | 89 | 26 (14.44%) | 29.21% |
| 460 | 180 | 158 | 113 | 104 | 31 (17.22%) | 29.81% |
| 520 | 180 | 155 | 102 | 91 | 23 (12.78%) | 25.27% |

From 380 to 460, victory increased by 2.78 percentage points. The paired 95% bootstrap interval spans −3.33 to +8.89 points. For each map, divide the difference in win counts by three. Resample the 60 differences together by map with replacement 10,000 times using NumPy default_rng(42), then take the 2.5th and 97.5th percentiles of the means. Evidence for a victory gain remains inconclusive.

## Does the policy prepare for a known Boss?

The [bridge](../../src/main.rs) exposes the current act's boss_id. The [macro encoder](../../python/sts2_rl/stage6/protocol.py) maps 12 encounters and an unknown category into the [run token](../../python/sts2_rl/terminal_10m/observation.py) used throughout the act.

The [tier 433 ablation](f5_boss_ablation.md) used greedy actions on 60 maps. Real, hidden and incorrect identities yielded 9, 11 and 14 victories respectively. All arms restored the real identity at Boss entry. Changing the ID also affects ordinary combat before arrival. Each intervention directly changed only 4 of 711 matched card decisions, including zero of 163 in Act 3. Another 23 and 25 probes switched to other action types. Greedy choices can conceal probability shifts. The experiment provides little evidence of direct card adaptation and leaves the effect on wins uncertain.

## Compute budget and hardware options

Rounds 449–488 averaged 205,714 decisions and 65.93 seconds per 512 games on the i7-13700K and RTX 4090 host. Collection took 30.96 seconds. Batch preparation, PPO and other work took 34.97 seconds. That implies about 671,000 games per uninterrupted day. KL early stopping affected 20 of 40 rounds, so update cost can change materially.

| Scenario | Seconds per round | Relative throughput |
|---|---:|---:|
| Measured local baseline | 65.93 | 1.00× |
| Combined collection throughput 1.5× | 55.61 | 1.19× |
| Combined collection throughput 2× | 50.45 | 1.31× |
| Combined collection throughput 3× | 45.29 | 1.46× |
| Ideal overlap with remote collection finishing within update time | 34.97 | 1.89× |

Synchronous estimates use 34.97 + 30.96 / collection multiplier, excluding communication and stragglers. Neither Mac has been benchmarked. First measure local simulation and batched inference on the M4 Max Studio and M5 Pro laptop. The current trainer assumes CUDA. Keep PPO on the 4090, distribute a frozen policy each round, collect complete trajectories locally and balance seeds by measured throughput. A preliminary 352-decision random-policy probe used about 9.8 KB per serialized observation and 358 bytes after batch compression. Measure full trained trajectories before sizing the network.

Overlapping collection with updates introduces stale policies. Record versions and behavior probabilities, measure policy drift and compare learning per hour against synchronous PPO. Evaluation and search are independent workloads for the Macs if synchronous collection gives little benefit.

## Next experiments

1. **Diagnose Boss losses.** Group by encounter, entry HP and deck. Replay identical entries with alternative combat actions. Separately branch earlier reward, shop and rest choices to test preparation. Include successful entries to measure regressions.
2. **Measure inference-time scaling.** Freeze a checkpoint and compare direct actions with 4, 16, 64, 256 and 1,024 rollouts per selected decision. Sample unseen outcomes from player-visible information. Never expose the actual future draw order or events. Record latency, simulator steps, floor distribution and victories on matched maps. Re-evaluate the hand-tuned policy with and without search on the same panel before claiming parity.
3. **Test whether search transfers to the policy.** Compare pure PPO, PPO with search distillation, and repeated search and distillation cycles at equal total compute. Evaluate each trained policy with search disabled and enabled. Search can provide training targets while a single learned policy still maps observations to actions. Keep hand-authored card preferences out of this comparison.

## Data provenance

The local F5 directory under `target/terminal_10m_f5/` contains `state.json` (batches indexed by round), `runs-506.json` through `runs-515.json` and `dev-tier-{380,460,520}-{1,2,3}.json`. Training rates use summed counts over each window. The aggregate JSON stores floor counts by outcome, indexed by cleared floor, and development win counts aligned with the ordered seed list. The [ablation records](f5_boss_ablation.json) are separate. No blind test results enter this report.

## Follow-up through round 522

The two adjacent 40-round windows each contain 20,480 games. The shorter row isolates new games since the floor study. It overlaps rounds 516–520 of the second window. All runs finished without truncation.

| Rounds | Mean cleared | Act 1 clear | Act 2 clear | Final Boss arrival | Win given arrival | Victories | KL stops | Planned steps completed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 441–480 | 39.24 | 90.88% | 62.95% | 56.32% | 26.62% | 3,070 (14.99%) | 23/40 | 68.7% |
| 481–520 | 39.11 | 89.59% | 63.41% | 56.99% | 27.43% | 3,202 (15.63%) | 23/40 | 72.0% |
| 516–522 | 39.34 | 90.26% | 64.23% | 57.73% | 28.18% | 583/3,584 (16.27%) | 5/7 | 73.7% |

Training victories rose slightly despite fewer Act 1 clears and a lower mean floor. On the matched development panel, tier 520 won eight fewer games than tier 460. Final Boss arrivals fell from 104 to 91 and conditional wins fell from 29.81% to 25.27%. The paired change in overall victory was −4.44 percentage points (95% bootstrap interval −12.22 to +3.33 using the method above). The direction of generalization remains uncertain. Retain tier 460 as a comparator and expand both checkpoints to nine matched draws before selecting a replacement.

The [Iteration 12 pilot](../it12_boss_distill/README.md) tested paired final Boss search and offline policy distillation from tier 520. None of the three students improved on the 30-entry probe panel.

The [500-map inference evaluation](../it12_boss_distill/paired_533.md) compared frozen tier 533 with and without final Boss search. Search gained seven wins and lost three. The observed 0.8 percentage point gain remains inconclusive.

## Learning-rate review through round 541

The active arm is F5. The tier 540 AdamW parameter group and run configuration both specify 5e-6. The following non-overlapping windows each cover 20,480 sampled training games without inference search or truncation. The last row is a shorter overlapping check.

| Rounds | Mean cleared | Final Boss arrivals | Win given arrival | Victories | KL stops | Planned steps completed |
|---|---:|---:|---:|---:|---:|---:|
| 421–460 | 39.18 | 11,483 (56.07%) | 26.24% | 3,013 (14.71%) | 23/40 | 69.32% |
| 461–500 | 39.07 | 11,524 (56.27%) | 27.17% | 3,131 (15.29%) | 16/40 | 82.04% |
| 501–540 | 39.32 | 11,795 (57.59%) | 27.99% | 3,302 (16.12%) | 28/40 | 60.24% |
| 532–541 | 39.76 | 3,036 (59.30%) | 30.01% | 911/5,120 (17.79%) | 4/10 | 72.00% |

The win trend supports keeping 5e-6 through round 600. Earlier Boss survival and final fight outcomes both contributed to the most recent 40-round gain. KL stops limit policy drift. Completing more optimizer steps can increase time per round and does not establish better learning. Mean probe KL fell from 0.01006 in rounds 501–540 to 0.00862 in the overlapping ten-round check. The latter is too short to establish a lasting change.

Reassess at 600 using matched no-search development maps. If progress stalls, compare 5e-6 and 3e-6 from the same checkpoint with identical optimizer state, sampling settings and seed schedule. Report performance against both elapsed time and games. An initialization from weights alone resets AdamW moments and confounds this comparison. No learning-rate change was made.

### Revised review horizon

Round 750 replaces round 600 as the next formal review. About 50 flat rounds would give limited evidence of a plateau given the recent variation across 40-round windows. A local continuation job waits for the original process to exit and checks for the completed round 600 snapshot before resuming. Only the total round count changes. Keep the learning rate at 5e-6 and search disabled. Compare rounds 541–610, 611–680 and 681–750 alongside matched no-search development results before deciding on a learning-rate experiment.

### Drawdown check through round 561

For each round, take the mean of the last ten round-level cleared-floor means. Measure its fall from the highest such mean ending in the last 20 rounds, including the current round. This fell from 40.070 at 545 to 38.739 at 561, a 1.330-floor drawdown. The largest comparable drop for endpoints 320–541 was 0.638. These overlapping windows describe a historical extreme and do not establish a cause.

| Training rounds | Mean cleared | Act 1 clears | Act 2 clears | Final Boss arrivals | Win given arrival | Victory | Mean KL | KL stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 542–551 | 39.918 | 4,678 | 3,393 | 3,105 | 24.73% | 768/5,120 (15.00%) | 0.01142 | 9/10 |
| 552–561 | 38.739 | 4,591 | 3,133 | 2,818 | 27.68% | 780/5,120 (15.23%) | 0.00895 | 5/10 |

Act 2 Boss arrivals fell from 4,336 to 4,162 and conditional wins fell from 78.25% to 75.28%. Together these account for 260 fewer Act 2 clears. The final fight win rate among survivors increased. Victories fell from 95 at 555 to 49 at 556, the largest one-round drop since 301, then recovered to 82 at 561. The standard deviation of round win rates fell from 2.35 to 2.04 percentage points comparing rounds 522–541 with 542–561, while the corresponding floor standard deviation rose from 0.74 to 0.81.

Keep the planned training configuration. Recheck Act 2 survival and rolling floors over the next 20 rounds. If both remain depressed, compare the retained 540 and 560 checkpoints on identical maps before attributing the drop to optimizer settings. The formal review remains at 750.

### Hypothesis — late-game improvement followed by early survival recovery

One possible explanation for the drawdown is a shift towards choices with a higher late-game payoff and greater early risk. F5 combines milestone advantages in the policy update. A shift in which skills improve first could emerge without an explicit schedule.

| Sampled rounds (5,120 games each) | Act 1 clear | Act 2 clear | Final Boss arrivals | Win given arrival | Victories |
|---|---:|---:|---:|---:|---:|
| 532–541 | 91.05% | 65.64% | 3,036 | 30.01% | 911 (17.79%) |
| 542–551 | 91.37% | 66.27% | 3,105 | 24.73% | 768 (15.00%) |
| 552–561 | 89.67% | 61.19% | 2,818 | 27.68% | 780 (15.23%) |
| 562–571 | 90.59% | 62.40% | 2,824 | 28.19% | 796 (15.55%) |

The latest window recovered 62 Act 2 clears but only six additional final Boss arrivals. The 16 extra wins mainly reflect higher conditional success. Both early and late rates were higher at 532–541, so ordinary recovery from a dip remains plausible. Survivor selection can raise conditional wins without improving combat skill.

At the 750 review, replay identical Boss entries across checkpoints to isolate combat play. Separately compare their pre-Boss policies on matched maps with a common frozen finisher. Count all maps in the latter comparison, including early losses. A sustained gain in full-run wins after early survival recovers would strengthen the hypothesis. Keep search off throughout.

### Representation audit

The [run encoder](../../python/sts2_rl/terminal_10m/observation.py) supplies eight token groups to the [Transformer](../../python/sts2_rl/terminal_10m/model.py). The F5 tier 560 checkpoint contains card (178 × 64), relic (305 × 64) and potion (50 × 64) lookup tables. Each includes padding and unknown rows. AdamW recorded 651,195 updates per table. This does not measure training coverage of individual items. Inventory or hand tokens and corresponding legal actions share the tables. Each group has its own learned projection to width 320 and a learned type vector. Eight layers of eight-head attention contextualize the tokens.

| Group | Numeric inputs per token | Lookup inputs |
|---|---:|---|
| Run | 265, including deck frequencies and current Boss one-hot | None |
| Combat | 157 | None |
| Enemy | 149, including 8 combat scalars, 15 intent channels, 125 power channels and relative ID rank | None |
| Hand | 33, including upgrade flag, previews and position | Card |
| Pile | 181, including card frequencies and pile type | None |
| Relic | 0 | Relic |
| Potion | 1 slot feature | Potion |
| Action | 226 | Card, relic and potion where present |

The [combat encoder](../../python/sts2_rl/stage2/encoder.py) omits monster kind even though the bridge emits it. Replacing all enemy kinds in the first captured Act 3 entry of shard 81000 left every feature and ID array unchanged. Replacing only boss_id with the unknown category changed the run group. The linear projection of a Boss one-hot supplies a learned identity vector. Ordinary enemy types lack this explicit identity channel. Deck and pile projections similarly learn card-specific columns separately from the hand lookup table.

### Neighborhood and reward-response study at tier 580

[Interactive atlas in the local worktree](../../target/f5_atlas/index.html) · [Numerical summary](f5_representation.json) · [Probe code](../../python/sts2_rl/terminal_10m/representation_probe.py)

**Mobile viewing.** The [scrollable card guide](../../target/f5_atlas/cards.html) works without JavaScript. Each of 80 cards shows its three nearest neighbors and the two relics with the largest absolute mean preference shifts. Print with CSS page sizing for one card per PDF page. In the interactive pages, tap a point, card name or matrix cell to keep details open until dismissed.

**Reading the illustrated atlas.** Hover or focus a point or name for the base effect. Select a heatmap cell to compare the card and relic side by side. The [mechanism comparison](../../target/f5_atlas/mechanisms.html) uses the same references for matrix labels, matched controls and relic scores. The heatmap measures changes in model preference. A high score alone does not establish a useful gameplay interaction.

The local [reference library](../../docs/refs/README.md) export matched 80 cards and 122 relics by simulator ID. All 202 thumbnails decoded in Chromium. Chinese text comes from the installed game with [base values](../../docs/refs/f5_values.json) transcribed from Spireborn card and relic models. Review them after balance changes. The overlay describes unupgraded cards outside combat. Rebuilding both pages from the same caches preserved the SHA-256 hashes of both numerical summaries.

To add the private overlay after the initial probes have populated the caches, run these commands from the repository root with Pillow installed. Under the ignored `target/` directory, the generator embeds the private overlay in each interactive page. Keep these files and `f5-local.js` out of published bundles. Outside that directory, keep the overlay alongside the HTML. Without an overlay at build time, the pages use handbook entries where available and retain simulator names elsewhere.

```sh
python3 docs/refs/export_f5.py "/path/to/Slay the Spire 2.pck"
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.representation_probe --reuse
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.mechanism_probe --reuse
```

The strongest local type grouping appeared for attacks in the final reward-action tokens. Anger's five nearest neighbors were PrimalForce, Conflagration, TwinStrike, Spite and Bully, all attacks. The first two principal components explain 69.5% of the normalized final action variation. Several types overlap in the plot. The full-dimensional neighborhood calculation helps distinguish local patterns from apparent two-dimensional separation.

| Card representation | Same type among five neighbors | Permutation p |
|---|---:|---:|
| Inherited F5 ID vectors | 31.5% | 0.846 |
| Tier 580 ID vectors | 32.0% | 0.803 |
| Hand projection of ID alone | 30.75% | 0.912 |
| Change in ID vectors since F5 initialization | 36.75% | 0.244 |
| Profile across relics | 43.0% | 0.0035 |
| Final reward-action tokens | 46.5% | 0.0005 |

The overall chance rate is 34.56%. Center each representation across objects, normalize rows and use cosine similarity excluding self. Each exploratory one-sided p value compares fixed neighbors with 1,999 random label permutations, with a plus-one correction and no multiplicity adjustment. PCA is for display only. Views are fitted independently. The 80 reward cards include 34 attacks, 28 skills and 18 powers.

| Final action type | Same type among five neighbors | Random excluding self |
|---|---:|---:|
| Attack | 65.3% | 41.8% |
| Skill | 39.3% | 34.2% |
| Power | 22.2% | 21.5% |

The policy receives card type explicitly. These results do not establish spontaneous discovery of card classes. Among the 122 common, uncommon, rare or shop relics, same-category neighbors made up 22.8% for ID vectors and 21.5% for final tokens against 25.1% chance. Rarity and shop source are weak proxies for function.

#### Cross-object associations

Instead of comparing independent lookup coordinates, hold the starter relic and offer fixed and substitute the second relic. For each of four constructed Act 1 contexts, rotate three-card offers with skip, padding the final offer with an earlier card excluded from scoring. This yields 9,760 card–relic combinations per context. Average the final normalized action tokens over relics and contexts, and the corresponding relic tokens over offers and contexts.

For each offer take the log probability of the card minus that of skipping. Within each context subtract row and column means and add the grand mean. Average these residuals for the heatmap. Cluster rows and columns by average linkage on cosine distance. Examples with matching signs in all four contexts include Rage with FrozenEgg (+2.91), Cinder with CharonsAshes (+2.36), and Rage with Chandelier (−2.51). These examples were selected after inspecting the matrix. The probe changes visible relic identity without simulating acquisition effects, upgrades or subsequent fights. Scores measure relative model preferences and cannot establish gameplay synergy.

To rebuild locally with the release bridge and retained F5 checkpoints, run the following from the repository root. The output is a standalone HTML file in `target/f5_atlas/index.html`.

```sh
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sts2_rl.terminal_10m.representation_probe
```

### Do mechanic clusters predict deck choices?

[Local interactive comparison](../../target/f5_atlas/mechanisms.html) · [Group estimates and membership](f5_mechanisms.json) · [Fixed-offer checks](f5_mechanism_pairs.json)

**Finding.** At tier 580, Exhaust cards had the clearest within-group similarity. Most of the excess tracked how the model scored the cards. We found no convincing group-wide tendency to take complementary cards. Several individual pairs deserve follow-up.

We assigned overlapping source and payoff roles from the local sts2-core card and power implementations. Exhaust sources exhaust other cards. Strength payoffs include multi-hit attacks and explicit scaling. Block covers generation and conversion, HP loss covers self-damage and triggers, and energy generators are paired with three-cost and X-cost cards. These are analyst hypotheses used only for evaluation. Existing model inputs include card type, cost, identity and engineered features.

[The probe](../../python/sts2_rl/terminal_10m/mechanism_probe.py) constructs eight Act 1 states per checkpoint. For each it adds one of 80 cards and scores all 80 possible reward cards in rotating three-card offers against skip. For the behavioral measure, exclude the diagonal, subtract row and then column means ignoring missing cells, and compare source-to-payoff cells with matched random pairs. For similarity, average final normalized reward-action tokens over decks and states, center across cards and compute mean cosine for distinct group members. The residual analysis first removes the linear regression of each token coordinate on the centered mean policy logit. This diagnostic may remove genuine decision information.

| Mechanic | ID cosine excess | Final cosine excess | After regression | Paired choice excess |
|---|---:|---:|---:|---:|
| Exhaust | +0.014 | +0.465 | +0.013 | −0.074 |
| Strength | −0.001 | +0.034 | −0.008 | +0.014 |
| Block | −0.004 | +0.201 | +0.011 | −0.061 |
| HP loss | −0.016 | −0.028 | −0.042 | −0.023 |
| Energy | −0.003 | +0.049 | −0.004 | −0.030 |

Differences are relative to 9,999 permutations within exact type and cost strata, with X separate. Singleton strata cannot move. One-sided p values test positive excess. Across 25 focal tier-580 checks (five groups by ID, final, residual, paired choice and one related relic), a conservative threshold is 0.002. Exhaust final cosine clears it (p = 0.0001), but the residual does not (p = 0.1909). The inherited F5 checkpoint already had +0.399 Exhaust excess. Block final cosine has nominal p = 0.0375. Additional exploratory relic response profile similarity was strongest for Exhaust (+0.136, unadjusted p = 0.0028). None of the five related relics showed a clear group-level preference, including CharonsAshes (p = 0.4547) despite the earlier individual Cinder observation.

#### Replication with fixed offers

[Six selected pairs](../../python/sts2_rl/terminal_10m/mechanism_pairs.py) were probed in 32 further constructed contexts per pair. Each direct effect holds the reward offer fixed and substitutes the source for all alternative cards of its type and cost, averaging over alternatives. Specificity subtracts the mean direct effect for other candidate cards of the target's type and cost, keeping the two distractors fixed. The broad screen instead permuted both endpoints and centered the entire choice matrix, so signs can differ. Scores are changes in log odds against skipping.

| Deck addition → candidate | Direct | Specificity | Positive specificity / 32 |
|---|---:|---:|---:|
| Inflame → TwinStrike | −0.020 | +0.294 | 27 |
| Inflame → Conflagration | +0.014 | +0.173 | 20 |
| Offering → Rupture | +0.098 | +0.112 | 23 |
| BurningPact → DarkEmbrace | −0.067 | +0.011 | 19 |
| FiendFire → FeelNoPain | +0.133 | +0.010 | 18 |
| Impervious → BodySlam | +0.037 | +0.056 | 28 |

Inflame favored TwinStrike relative to other one-cost attacks, while the direct effect was near zero. FiendFire raised FeelNoPain versus skip in all 32 checks but showed little specificity. Impervious → BodySlam was already positive in 29 of 32 contexts at initialization. Pair selection was exploratory. No games were played to measure causal returns. Rebuild the preceding atlas first, then run the following from the repository root.

```sh
export PYTHONPATH=python OPENBLAS_NUM_THREADS=1
.venv/bin/python -m sts2_rl.terminal_10m.mechanism_pairs
.venv/bin/python -m sts2_rl.terminal_10m.mechanism_probe
```

### How many pieces does an Ironclad synergy require?

This qualitative review of STS2 guides and player reports distinguishes the smallest useful interaction from the conditions for a reliable turn. The examples were checked against the local bridge's sts2-0.111.0 rules. Guides span patches and favor memorable interactions. They cannot establish population frequencies.

| Pieces | Example | Mechanism and evidence |
|---|---|---|
| Two | Inflame and TwinStrike | Each hit benefits from Strength. The [Ironclad guide](https://playtested.guide/slay-the-spire-2/guides/ironclad-builds/) describes the general multi-hit benefit. |
| Two | FiendFire and DarkEmbrace | The initial hand fuels damage and draws replacements. Newly drawn cards escape that original exhaust batch, as described in a [player timing discussion](https://www.reddit.com/r/slaythespire/comments/1v9b6ic/need_some_quick_guidance_i_have_fiend_fire/). |
| Three | FiendFire, FeelNoPain and Juggernaut | Exhaust events generate Block, which triggers damage. [Players describe this chain](https://www.reddit.com/r/slaythespire/comments/1wi5qqq/what_synergies_have_you_discovered_that/) and the ordered Tremble, MoltenFist, Dominate conversion from Vulnerable to Strength. |
| Four | FiendFire, FeelNoPain, DarkEmbrace and CharonsAshes | One exhaust event can pay out in Block, draw and area damage. This combines the pair above with effects in the [exhaust guide](https://dood.gg/zh/杀戮尖塔2/铁甲战士/套牌/消耗构筑/). Separate payoffs can each work without all four pieces. |
| Four roles | RainbowRing plus an Attack, Skill and Power | All three types must be played in one turn for the relic bonus. The specific cards are interchangeable. See the [relic description](https://sts2.gg/zh/relics/rainbow-ring). |

[Pact's End](https://slaythespire.wiki.gg/wiki/Slay_the_Spire_2%3APact%27s_End) needs three cards already exhausted. One mass exhaust effect can supply the entire threshold, so counting unique IDs alone misstates the difficulty. [Untapped's guide](https://sts2.untapped.gg/en/characters/ironclad) recommends flexible early picks and mixing packages. A long list of compatible cards is not proof that every member is necessary.

For F5, retain pairwise probes and add factorial comparisons. Fix a Juggernaut offer and vary FiendFire and FeelNoPain independently with matched replacements. Compute the interaction as the both-present score minus each single-present score plus the neither-present score. Repeat with a fourth component switched on and off to separate joint effects from independent triggers. Evaluate log odds and realized returns separately. The [bridge](../../src/main.rs) exports relic kinds, and the [combat encoder](../../python/sts2_rl/stage2/encoder.py) includes exhaust count but omits RainbowRing's per-turn card-type counters. Check observability before attributing missed combinations to insufficient model capacity.

### Audit of negative atlas scores at tier 580

A negative cell cannot establish that two mechanics conflict. The original card matrix compares centered policy responses with shuffled pairs. The relic heatmap centers both axes across four offers per card and swaps the observed relic identity without applying its acquisition or reward hooks. Neither measures the change in run victories. The following [paired audit](f5_preference_audit.json) uses the same checkpoint. All 80 reward cards and 122 relics were present in the encoder vocabulary.

**Cinder and Evil Eye.** Cinder deals 18 damage and exhausts a random card in hand. Playing Evil Eye later that turn grants 16 instead of 8 Block if it survives. Both base cards together cost three energy. This conditional interaction can coexist with weak evidence for drafting the pair.

| Same eight original contexts, Cinder in deck and Evil Eye on offer | Mean score | Positive contexts |
|---|---:|---:|
| Replace each other two-cost attack with Cinder, holding the offer fixed. Measure log odds of Evil Eye versus skip. | +0.1840 | 8/8 |
| Keep the same comparison after subtracting row and column means, excluding duplicates | −0.0726 | 3/8 |
| Compare the centered cell against random type and cost matches at both ends, as displayed | −0.1891 | 0/8 |

The first reversal occurs when subtracting the overall tendency to take rewards. The final comparison changes the candidate as well. Different candidates in the original sweep often faced different competing offers.

In 64 fresh synthetic Act 1 contexts, Cinder versus six other two-cost attacks raised Evil Eye log odds against skip by 0.1555 on average (60 positive). The mean change in policy probability was +0.35 percentage points (14 positive). Subtracting the change for other one-cost skills facing the same two competitors left +0.00029 log odds (34 positive). The controls include other exhaust cards such as Fiend Fire. This test does not isolate the value of exhaust itself. Adding Cinder versus leaving the deck one card shorter changed Evil Eye probability by −0.07 percentage points and yielded one extra greedy pick. These estimands have different baselines.

**Selected relic checks.** Each row uses 64 paired synthetic states. Keep the starting relic, deck and reward identities fixed within a pair. Change the second relic from absent to present. Probability refers to the model distribution over three cards and skip. Greedy counts use the largest logit. The first column uses the old four-context score in different units.

| Relic and candidate | Old centered score | Mean probability change (pp) | Net greedy picks |
|---|---:|---:|---:|
| Charon's Ashes and Cinder | +2.360 | +4.84 | +2 |
| Charon's Ashes and Burning Pact | −0.200 | −0.003 | 0 |
| Charon's Ashes and Stoke | −1.194 | −12.44 | −7 |
| Strike Dummy and Twin Strike | +1.167 | +7.21 | +4 |
| Frozen Egg and Inflame, identity only | −2.126 | +3.17 | +2 |
| Frozen Egg and Inflame, upgrade every offered Power | −2.126 | +14.98 | +9 |
| Frozen Egg and Rage, identity only | +2.914 | +5.34 | +4 |
| Frozen Egg and Rage, upgrade every offered Power | +2.914 | −0.68 | 0 |

Frozen Egg normally upgrades Power rewards in the simulator. The extra arm mirrors that change in the observed offer, including competitors. Rage is a Skill. Upgrading competing Powers can change the choice even when the focal card stays unchanged. The observed discrepancy for Stoke warrants a separate gameplay test. These are selected examples from a synthetic distribution, with no combat rollouts or independent estimate of player benefit.

Run `PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.audit_preferences` with the retained tier 580 checkpoint and original atlas caches, then rebuild both HTML probes with `--reuse`. The pages attach results only when the checkpoint hash matches.

### Cinder and Evil Eye in paired full runs

**Question.** How much more does replacing a Defend with Evil Eye help when a Strike has already been replaced by Cinder? The outcome is an F5 victory in Ironclad A0 Overgrowth. This measures the interaction of two starter substitutions under a fixed policy. It differs from adding a free reward, from comparing the two cards with other cards of the same cost, and from the value of a forced combat sequence.

**Design.** The [evaluation](../../python/sts2_rl/terminal_10m/factorial.py) replayed the greedy, search-free tier 580 opening for seeds F5GAMEPAIR0 through F5GAMEPAIR127 on the RTX 4090. It verified identical observations through the first map, then changed the first unupgraded Strike and/or Defend in place, preserving deck size and slot order. The offline bridge edits bypass acquisition hooks. No starting deck already contained either card. All later choices were free, including acquiring, removing and upgrading either card. Common starting seeds do not force identical draws or paths once actions diverge.

Eight of 512 trajectories reached the 2,500-step cap, across seeds 37, 98 and 111. The main analysis omits all four arms of each affected seed. [Seed-level outcomes and intervals](f5_gameplay.json) use 125 complete blocks. The [report script](../../python/sts2_rl/terminal_10m/factorial_report.py) resamples whole seed blocks 20,000 times with replacement, using percentile intervals and bootstrap seed 580.

| First map intervention | Act 1 cleared | Act 2 cleared | Mean floors cleared | Victories |
|---|---:|---:|---:|---:|
| Keep both starters | 93.6% | 71.2% | 41.29 | 23/125 (18.4%) |
| Cinder for Strike | 95.2% | 73.6% | 41.96 | 27/125 (21.6%) |
| Evil Eye for Defend | 96.0% | 78.4% | 42.91 | 26/125 (20.8%) |
| Both substitutions | 96.8% | 76.8% | 42.88 | 30/125 (24.0%) |

**Interpretation.** The combined arm gained 5.6 percentage points over baseline (95% paired interval −2.4 to +14.4). Evil Eye added exactly 3 net wins with Cinder and 3 without it. The additive victory interaction was 0.0 points (−9.6 to +10.4). The floor interaction was −0.704 floors (−2.792 to +1.344). Counting timeouts as non-victories gives 23, 27, 27 and 31 wins in all 128 blocks, again zero interaction. The uncertainty still allows meaningful synergy or interference. These runs cannot establish equivalence.

In the combined arm, both cards appeared in hand together in 124 of 125 games, across 698 distinct floor and round combinations. The policy explicitly played Evil Eye after Cinder in the same round 44 times across 38 games. These counters omit automatic plays. Co-presence does not guarantee energy, useful incoming damage, survival of Evil Eye after random exhaust, or availability of a legal target. The sequence can also occur after drawing Evil Eye later in the round. Dividing the two counts would not estimate the fraction of feasible combos used.

The earlier −0.1891 draft residual cannot be read as a negative victory interaction. Likewise, the near-zero matched draft contrast and zero observed victory interaction are insufficient to establish that F5 recognizes the mechanic. A sharper test would pair combat snapshots where both plays are legal and compare subsequent damage and survival under alternative first actions.

```sh
cargo build --release --locked
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.factorial target/f5_atlas/gameplay.json --batch 64
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.factorial_report target/f5_atlas/gameplay.json experiments/terminal_10m/f5_gameplay.json
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.mechanism_probe --reuse
```

The evaluation requires a fresh output path. The last step uses the original atlas caches and adds the gameplay panel only for the matching tier 580 replacement experiment.

### What the zero difference measures

The marginal victory change for Evil Eye was +2.4 percentage points in both arms (20.8% minus 18.4%, and 24.0% minus 21.6%). This is a local comparison of four probabilities. It does not assume an unlimited sequence of additive gains. Preserving the marginal gain could indicate complementarity if comparable unrelated cards usually show diminishing returns. We have no empirical estimate of that reference distribution here.

Let p0, pA and pB denote the observed baseline and single substitutions, q = 1 − p, and odds(p) = p / q. The [sensitivity analysis](f5_gameplay.json) recomputes each benchmark in each paired bootstrap draw.

| Benchmark | Predicted joint victory rate | Observed minus prediction (pp) | Paired 95% interval (pp) |
|---|---:|---:|---:|
| Add the two local changes in probability | 24.00% | 0.00 | −9.60 to +10.40 |
| Multiply relative failure rates, 1 − qA qB / q0 | 23.91% | +0.09 | −9.35 to +10.43 |
| Multiply odds ratios, joint odds = odds(pA) odds(pB) / odds(p0) | 24.29% | −0.29 | −12.50 to +10.23 |

The failure benchmark compounds reductions in remaining failures. The odds benchmark compounds changes in log odds. Neither benchmark defines mechanistic independence. The point estimates are close relative to sampling error. The [paired outcomes](f5_gameplay.json) include nine seeds won only by the joint arm and five won only by the baseline. Equal net gains can conceal large differences in individual runs. Trajectories can diverge after the intervention.

### Combat order on the same saved state

The [combat experiment](../../python/sts2_rl/terminal_10m/combat_pair.py) replayed the 128 dual-substitution openings with the same frozen greedy F5 policy. It saved the first qualifying decision per floor with both cards legal and enough energy for their listed costs. There were 599 decisions from 127 seeds. Two source runs reached the full-run step limit later. All 2,995 diagnostic branches finished. The engine cloned the original draw order and random state. Decisions used visible observations only. The policy selected the highest-scoring legal target for Cinder. Forced sequences tried the same second card and target immediately. If unavailable, control reverted to the policy. The unforced arm could choose any action. These are local interventions, with no lookahead used by the playing policy.

| Intervention | Combat wins out of 599 | Mean HP at next round or fight end | Mean final combat HP |
|---|---:|---:|---:|
| Free policy | 576 | 71.20 | 65.79 |
| Force only Cinder first | 574 | 70.82 | 65.22 |
| Force only Evil Eye first | 575 | 71.41 | 65.65 |
| Attempt Cinder then Evil Eye | 573 | 71.85 | 65.34 |
| Attempt Evil Eye then Cinder | 574 | 70.87 | 64.30 |

The [combat results](f5_combat_pair.json) use paired, opportunity-weighted differences and 10,000 bootstrap resamples clustered by run. Attempting Cinder then Evil Eye preserved 1.05 more final HP on average than the reverse order (95% interval +0.64 to +1.44). Versus the free policy the same sequence changed final HP by −0.45 (−1.05 to +0.14). Forcing only the first action changed the comparison. Cinder first versus Evil Eye first yielded −0.43 final HP (−0.96 to +0.10). An order advantage therefore does not justify forcing Cinder as a general rule.

Evil Eye appeared in the exhaust pile after Cinder in 112 cases. Cinder immediately won 109 fights. Both orders were immediately legal in 374 cases. In this selected subset, Cinder then Evil Eye yielded +1.91 final HP versus the reverse. In the 112 exhaust cases the difference was −0.33. These subsets depend on branch outcomes and cannot be selected by the policy in advance. The free policy opened with Cinder 112 times, including 61 immediate wins. When Evil Eye remained immediately legal after a freely chosen Cinder, the policy played it next in 26 of 36 cases. This behavior is consistent with exploiting the interaction, but does not establish that the model learned the underlying rule.

Run the commands below with a fresh output path, then regenerate the mechanism view with the existing caches.

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.combat_pair target/f5_atlas/combat_pair.json
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.combat_pair_report target/f5_atlas/combat_pair.json experiments/terminal_10m/f5_combat_pair.json
```

### Does an available partner change the policy's preference?

**Design.** The [paired preference probe](../../python/sts2_rl/terminal_10m/preference_pair.py) used 256 new seeds F5COND0 through F5COND255. Tier 580 generated the same underlying states for all three checkpoints. For each seed we kept the first three-card reward at or after floor 5 in Act 1. The primary comparison inserts a focal card alongside two original competitors, varies its position by seed, and offers skip. It removes unrelated reward actions. This is a controlled offer on a recorded state. It does not measure how often that offer arises naturally. Within a pair only the owned partner changes. We exclude existing copies of the test items and controls, three egg relics and offers lacking two suitable competitors.

The [machine-readable results](f5_preference_pair.json) distinguish policy probability over all actions, two-option conditional share, log probability ratio, rank against a specified rival and the actual greedy choice. Up and down counts for the greedy choice are switches to and away from the focal card. The intervals are 5,000 paired resamples of seeds per comparison. These exploratory comparisons share states and have no multiplicity correction.

| Add to inventory → candidate | Seeds | Initial change (pp) | Tier 580 change (pp) | Tier 640 probability | Tier 640 change (pp), 95% interval | Greedy switches to / away at 640 |
|---|---:|---:|---:|---:|---:|---:|
| Cinder → Evil Eye | 193 | −0.009 | −0.020 | 0.108% → 0.094% | −0.014 [−0.022, −0.008] | 0 / 0 |
| Evil Eye → Cinder | 231 | −0.124 | +0.517 | 6.165% → 6.800% | +0.635 [+0.391, +0.919] | 0 / 0 |
| Strike Dummy → Twin Strike | 180 | +1.782 | +5.659 | 66.265% → 75.891% | +9.626 [+6.561, +13.089] | 17 / 0 |
| Strike Dummy → Headbutt | 180 | +0.875 | −6.266 | 16.116% → 9.030% | −7.086 [−9.172, −5.142] | 0 / 19 |

**Specificity.** At tier 640, swapping Perfected Strike for Cinder increased Evil Eye by only 0.015 pp. In the same contexts the difference from the response of Shrug It Off was −0.002 pp (−0.036 to +0.029). Reversing the direction, swapping Shrug It Off for Evil Eye raised Cinder by 0.60 pp and changed three greedy choices in its favor. Adding Evil Eye without replacing anything changed no Cinder greedy choices. The effect depends on the comparison. Strike Dummy produced a much clearer selective shift. Twin Strike gained 16.71 pp relative to Headbutt's change (13.36 to 20.32) when using the same two other competitors in separate offers. A direct head-to-head offer already heavily favored Twin Strike without the relic, leaving little room to shift its two-option share. Partner sensitivity is evidence of a conditional policy. It cannot by itself prove a general concept or a gain in victories.

**Combat choice.** The first encounter in 254 eligible runs also provided controlled opening hands. Four starter slots were changed to Cinder, Perfected Strike, Evil Eye and Shrug It Off. We exchanged one card in hand with one in the draw pile, preserving deck composition. At tier 640, exchanging Shrug It Off for Evil Eye raised Cinder's probability across all actions from 0.008% to 2.390%, but its share against Perfected Strike alone fell by 1.33 pp. Removing a strong alternative can raise several other actions. In 125 states where both block cards remained playable after either attack, Evil Eye had an 8 Block preview in both branches despite its exhaust bonus. Its full-action probability fell from 0.144% after Perfected Strike to 0.075% after Cinder. This is a selected subset with different post-attack states, including enemy health and hand size. The preview alone does not reveal the bonus. The encoder still exposes pile contents.

**Interpretation.** A reliable conditional effect during combat can be infrequent or replaceable over a run. Cinder and Evil Eye require timing, energy, a surviving block card and a reason to block. Drafting also incurs an opportunity cost. A weak draft response is consistent both with sensible discounting of a situational combination and with failure to exploit it. To distinguish these, estimate the value of the actual alternative forgone on matched reward branches. An informative policy test asks whether preference rises in contexts where that estimated marginal value rises.

Reproduce with `PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.preference_pair` on CUDA with the three retained checkpoints. Add `--reuse` for the cached states. Regenerate the mechanism page with its existing `--reuse` command. The preference selector is independent of the embedding plots.

### Does the negative score imply a conflict?

**Decomposing the original cell.** The tier 580 Cinder → Evil Eye score of −0.18910 ranked eighth from the bottom in the 7 × 16 block of two-cost attacks and one-cost skills. The block includes other exhaust interactions. Its cells are neither independent samples nor guaranteed neutral pairs. Within that block the Cinder row averaged −0.07307, the Evil Eye column −0.12684 and the overall mean −0.00082. Removing both block-specific main effects gives −0.18910 − (−0.07307) − (−0.12684) + (−0.00082) = +0.00998. The original global centering allowed systematic differences across cost and type strata to remain. The small positive residual describes this matrix only. Its sign is insufficient to infer beneficial gameplay.

**Common offers.** The [matched panels](../../python/sts2_rl/terminal_10m/preference_controls.py) reuse the 256 reward states and remove any state already containing a tested item in the panel or an egg relic. Each retained state must supply two other reward options shared by every arm. Changing the set of eligible states explains differences from the earlier, larger pairwise samples. The [estimates](f5_preference_controls.json) report log odds against skip, full choice probability and greedy selection, with paired percentile intervals over 5,000 resamples. The intervals describe seed variation for fixed card lists, not uncertainty across all possible control choices.

**Cinder and Evil Eye.** Across 123 common offers, replacing Perfected Strike, Fight Me, Tear Asunder, Unrelenting or Uppercut with Cinder, averaging these five alternatives, changed Evil Eye's probability by +0.016 pp at 580 (95% interval −0.001 to +0.043) and +0.008 pp at 640 (−0.001 to +0.019). None of the five controls directly exhausts a card in hand. They can still interact through costs, timing or other effects. Directly adding Cinder to a shorter deck reduced Evil Eye by 0.011 pp at 640, with no switches to or away from Evil Eye. Relative to the average change for Armaments, Shrug It Off, Colossus and Taunt, the matched change was −0.229 pp (−0.344 to −0.130). That latter contrast largely reflects gains for Taunt and Colossus. It should not be interpreted as Evil Eye becoming less likely in absolute terms under the matched substitution. No result here establishes a conflict.

**Strength.** In 97 common contexts, replacing Stone Armor with Inflame increased the mean probability shift for four fixed multi-hit attacks relative to four one-hit attacks by 0.035 pp at F5 initialization, 0.653 pp at 580 and 1.106 pp at 640 (95% interval +0.800 to +1.415). All eight cost one energy. The single-hit controls were Iron Wave, Headbutt, Thunderclap and Pommel Strike. Headbutt's decline accounted for much of the tier 640 difference. This small panel cannot establish a general rule for all attacks.

| Focal attack | Base hits | Tier 640 change adding Inflame (pp) | Replacing Stone Armor (pp) | Promotions / demotions on addition |
|---|---:|---:|---:|---:|
| Twin Strike | 2 | +0.72 | +0.58 | 0 / 0 |
| Thrash | 2 | −1.81 | −0.81 | 0 / 2 |
| Sword Boomerang | 3 | +2.24 | +0.98 | 3 / 0 |
| Conflagration | 4 per enemy | +0.94 | +0.18 | 1 / 0 |

**Offering and Rupture.** Across 233 contexts at tier 640, adding Offering shifted Rupture by −0.022 pp and adding Rupture shifted Offering by +0.037 pp. Neither changed the greedy selection of the focal card. Rupture started near the probability floor (0.079%) and Offering near the ceiling (97.222%). Offering loses 6 HP in one event, so a base Rupture already in play grants one Strength from that event. The mechanical trigger alone does not determine whether either card should be drafted.

Reproduce with `PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.preference_controls` after collecting the preference states. The original cell also requires the tier 580 mechanism cache. Regenerate the mechanism page with `--reuse`.

## Plateau review through round 700

**Decision.** Keep 5e-6 and no search through the scheduled round 750 review. The average sampled policy improved over the previous 50 rounds. Within rounds 651–700, the win trend is close to flat but too noisy to establish a sustained plateau. The final ten rounds lost ground in both Act 2 survival and final Boss conversion.

### Sampled training performance

Each round contains 512 games on new seeds, collected before that round's update. The first four rows are consecutive non-overlapping windows. The last two split the final 20 rounds. One game at round 664 reached the 2,500-step limit alternating between rest and card selection and counts as a non-win.

| Rounds | Mean cleared | Act 1 clear | Act 2 clear | Final Boss arrival | Win given arrival | Victory |
|---|---:|---:|---:|---:|---:|---:|
| 501–550 | 39.45 | 90.32% | 64.70% | 58.23% | 27.35% | 15.93% |
| 551–600 | 39.33 | 90.89% | 63.60% | 57.00% | 27.78% | 15.84% |
| 601–650 | 39.77 | 91.06% | 65.70% | 59.67% | 27.30% | 16.29% |
| 651–700 | 40.18 | 91.29% | 67.89% | 62.30% | 30.12% | 18.77% |
| 681–690 | 40.40 | 91.27% | 68.91% | 63.71% | 31.15% | 19.84% |
| 691–700 | 39.95 | 91.09% | 66.62% | 61.33% | 28.76% | 17.64% |

Between the last two full 50-round windows, wins increased from 4,170 to 4,804 per 25,600 games. The change was +2.48 percentage points (approximate 95% interval +1.16 to +3.79) and +0.41 cleared floors (+0.12 to +0.69). A symmetric decomposition of win rate as arrival times conversion assigns +0.75 points to reaching the Boss and +1.72 to winning given arrival. Each rate change is multiplied by the midpoint of the other rate. Different survivors, decks and entry HP may account for some of the conversion gain.

Regressing round win rate on time gives +4.54 points per 100 rounds over 601–700, but just +0.23 per 100 over 651–700 (interval −5.20 to +5.66). The latter is a slope in common units, not a forecast. Intervals use normal approximations with Newey–West covariance and 10 lags on round-level observations. The window contrast uses a binary indicator for the second half. These are descriptive checks from one evolving run. The last 50 rounds had mean probe KL 0.00937 versus 0.00913 previously, KL stops in 54% versus 60% of rounds, and mean entropy 0.274 versus 0.288. No clear step-size instability is evident.

### Matched no-search checkpoint evaluation

The same 512 maps were used for each checkpoint, combining the 60 Stage 6 development maps with F5CHECK0 through F5CHECK451. The policy took the highest-probability action in full precision with 96 workers in two batches of 256. The latest weight at evaluation launch was round 697. A step limit counts as a non-win. This panel is separate from the sampled training windows.

| Checkpoint | Act 2 reached | Act 3 reached | Final Boss arrivals | Victories | Win given arrival | Step limits |
|---|---:|---:|---:|---:|---:|---:|
| 610 | 486 | 386 | 369 | 111 (21.68%) | 30.08% | 1 |
| 680 | 479 | 379 | 359 | 133 (25.98%) | 37.05% | 0 |
| 697 | 491 | 391 | 371 | 123 (24.02%) | 33.15% | 0 |

| Checkpoint comparison | New wins | Lost wins | Net change (pp) | Paired 95% interval (pp) | Both reached Boss | Wins there, earlier → later |
|---|---:|---:|---:|---:|---:|---:|
| 610 → 680 | 76 | 54 | +4.30 | [-0.20, +8.59] | 296 | 91 → 113 |
| 610 → 697 | 67 | 55 | +2.34 | [-1.76, +6.64] | 304 | 96 → 103 |
| 680 → 697 | 58 | 68 | -1.95 | [-6.25, +2.34] | 305 | 116 → 104 |

Paired intervals use 10,000 map bootstrap replicates with NumPy default_rng(42) for each contrast. Every interval includes zero. The only timeout was F5CHECK114 at a rest site under round 610. The common-arrival subset controls for map identity but leaves decks and entry health free to vary. Checkpoint SHA-256 prefixes in table order are 58f0d8b43926, 0fb41c86d09d and e3bca1743010.

Training continued during evaluation. Through round 704, the last 50 rounds averaged 40.15 cleared floors and 18.92% victories, versus 39.83 and 16.78% in the preceding 50. At round 750 compare 681–750 against 611–680 and repeat the matched panel. If sampled and greedy outcomes both stop improving, a controlled learning-rate comparison becomes worthwhile.

## Round 750 review

The original F5 run completed 384,000 sampled games. P0 was disabled throughout. Round 750 collected 110 wins in 512 games with a 40.33 mean and 47 median cleared floors before the final update. The last 50 rounds set the highest rolling 50-round means of all 750 rounds for both cleared floors (40.695) and victory (19.367%). Rolling records are descriptive because the windows overlap.

### Sampled training games

The first three rows are the previously selected comparison windows of 35,840 games each. The last two are a shorter sensitivity check of 25,600 games each.

| Rounds | Mean cleared | Act 1 clear | Act 2 clear | Final Boss arrival | Win given arrival | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 541–610 | 39.53 | 91.04% | 64.44% | 58.21% | 26.72% | 5,574 (15.55%) |
| 611–680 | 39.91 | 91.17% | 66.53% | 60.45% | 29.13% | 6,310 (17.61%) |
| 681–750 | 40.55 | 92.35% | 68.83% | 63.39% | 30.27% | 6,877 (19.19%) |
| 651–700 | 40.18 | 91.29% | 67.89% | 62.30% | 30.12% | 4,804 (18.77%) |
| 701–750 | 40.70 | 92.82% | 69.26% | 63.73% | 30.39% | 4,958 (19.37%) |

Compared with 611–680, the last 70 rounds gained 0.64 floors (approximate 95% interval +0.30 to +0.98) and 1.58 percentage points of victory (+0.53 to +2.64). The last 50 versus the previous 50 gained 0.51 floors (+0.26 to +0.77) and 0.60 points of victory (−0.45 to +1.66). The round 700 methodology uses a window indicator with Newey–West standard errors and 10 lags. These intervals reflect variability within one training run.

The latest 50-round victory gain splits into about 0.43 points from reaching the final fight and 0.17 from conversion, using midpoint weights. Over those 50 rounds the fitted win slope was +0.44 points per 100 rounds (−1.78 to +2.66). Progress in survival is clearer than continued improvement in victory. Mean KL was 0.00984 against the 0.01 target. Round-level entropy declined from 0.274 to 0.256 between the two 50-round windows. This alone does not justify lowering the learning rate.

### Same-map evaluation after the update

We repeated the round 700 review protocol for tier 750, keeping the old input schema, identical 512 development maps and order, full precision, greedy choices, no search and 96 workers. The earlier three results use the original saved evaluations. Checkpoint hashes were verified. The tier 750 SHA-256 prefix is 550fef892300. Intervals below use 10,000 paired map bootstrap resamples with NumPy default_rng(42).

| Checkpoint | Act 2 reached | Act 3 reached | Final Boss arrivals | Victories | Win given arrival | Step limits |
|---|---:|---:|---:|---:|---:|---:|
| 610 | 486 | 386 | 369 | 111 (21.68%) | 30.08% | 1 |
| 680 | 479 | 379 | 359 | 133 (25.98%) | 37.05% | 0 |
| 697 | 491 | 391 | 371 | 123 (24.02%) | 33.15% | 0 |
| 750 | 466 | 365 | 345 | 117 (22.85%) | 33.91% | 4 |

| Checkpoint comparison | New wins | Lost wins | Net change (pp) | Paired 95% interval (pp) | Both reached Boss | Wins there, earlier → later |
|---|---:|---:|---:|---:|---:|---:|
| 610 → 750 | 62 | 56 | +1.17 | [-2.93, +5.27] | 287 | 88 → 106 |
| 680 → 750 | 50 | 66 | -3.12 | [-7.23, +0.98] | 286 | 108 → 103 |
| 697 → 750 | 54 | 60 | -1.17 | [-5.27, +2.93] | 300 | 96 → 108 |

All three paired victory intervals include zero. Tier 750 reached Act 2 on 25 fewer maps than 697 (−4.88 points, paired 95% interval −7.23 to −2.73). A CPU greedy replay confirmed repeated Smith then Cancel Selection on S6DEV8, F5CHECK114 and F5CHECK142 on floor 16 and F5CHECK332 on floor 29. All four hit the 2,500-step limit in the GPU evaluation and count as non-wins. Even crediting four hypothetical victories leaves 121/512, below both 697 and 680. This upper bound does not estimate how a corrected policy would perform.

**Recommendation.** Continue the unchanged F5 control for another 100 rounds at 5e-6, with a check at 800 and a decision at 850. Keep 680 as an evaluation reference. Assess greedy Act 1 survival, timeouts and whole-run victories alongside sampled results. Use a fresh paired map panel before promoting a checkpoint. Keep any P0 comparison separate so changes in observed state do not confound the continuation. No training was started by this review.

## Does the evaluation gap imply overfitting?

The training log averages a changing, stochastic policy. A greedy checkpoint evaluation holds the policy fixed and always takes the largest action score. The comparison of 611–680 against 681–750 measures a change between two 35,840-game windows. A comparison of checkpoints 680 and 750 measures just the endpoints. The signs can differ even on one map distribution.

The first 750 rounds use disjoint contiguous S6TRB seed labels from 85504 through 469503. Each batch is scored before using it for the update. The score listed at training round 750 therefore comes from checkpoint 749. Checkpoint 680 won 108/512 in the next training batch (681) and checkpoint 750 won 103/512 in batch 751. These were different maps. A decline of five wins is too small to establish a trend. This online measurement makes simple memorization of past seed labels a weak explanation. It does not rule out specialization to the simulator, its map distribution or sampled action selection.

### Fresh matched-map check

We reused neither the earlier evaluation seeds nor the training labels. Both original F5 checkpoints played F5GENERAL0 through F5GENERAL511, without search or P0. Each played once greedily and once with policy sampling. All four conditions used float32, the same 2,500-step cap, five parallel workers with 24 engines each, and two groups of 256. The sampling RNG was reset to 750680 for each checkpoint. Divergent batches can consume randomness differently. Pairing is by map only. Unlike this check, the training process uses BF16. Each percentage-point contrast subtracts 680 from 750. Intervals use 10,000 paired map resamples and NumPy default_rng(42).

| Panel and action rule | Round 680 | Round 750 | Net change (pp) | 95% interval (pp) | Gained / lost wins |
|---|---:|---:|---:|---:|---:|
| Earlier 512, greedy | 133 (25.98%) | 117 (22.85%) | −3.13 | [−7.23, +0.98] | 50 / 66 |
| Fresh 512, greedy | 137 (26.76%) | 115 (22.46%) | −4.30 | [−8.59, −0.19] | 49 / 71 |
| Fresh 512, sampled | 104 (20.31%) | 115 (22.46%) | +2.15 | [−1.96, +6.45] | 67 / 56 |

On fresh greedy maps the two policies each passed Act 1 in 471 games. They reached the final Boss 346 versus 341 times and won 39.60% versus 33.72% of those fights. On the 275 maps where both reached it, victory counts were 113 versus 102. Entry decks and health can still differ. Two additional tier 750 games, F5GENERAL1 and F5GENERAL320, timed out with over 1,200 rest-site decisions each.

Across both greedy panels, tier 680 won 270/1,024 and tier 750 won 232/1,024. The paired difference was −3.71 points (bootstrap interval −6.64 to −0.78). The symmetric split attributes −0.67 points to fewer arrivals and −3.04 points to lower conversion. This is descriptive. The earlier panel helped select the comparison and must not be presented as a new confirmatory test. On fresh maps alone the two-sided exact discordant-pair test gives p = 0.055. The fresh result is near the conventional boundary and inference depends on the method. Even if all six timeouts became wins, they could recover at most six of the 38 missing victories.

Under sampling on fresh maps, Act 1 passes were 457 versus 460, final arrivals 308 versus 310 and conditional victory 33.77% versus 37.10%. No sampled game timed out. Greedy minus sampled victory shrank from +6.45 points at 680 to zero at 750. The paired difference of those gaps was −6.45 points (95% bootstrap interval −12.50 to −0.39, resampling the four outcomes together per map). Each sampled arm has only one draw per map. The point estimates are consistent with a change in how well the top action represents the trained stochastic policy. They do not establish a particular cause, and the matching 115-win totals at 750 do not imply identical decisions.

The clearest signal is a regression in greedy play relative to tier 680. The stochastic-policy comparison remains inconclusive. Neither comparison identifies a training versus held-out generalization gap. A seed-memorization test would require comparing previously trained and unseen maps with the same frozen policy, action rule and matched map mix. For checkpoint selection, track both action rules on identical maps and use additional sampled draws. Retain 680 as a greedy reference and separately track repeated campfire actions. No training settings changed in this audit.
