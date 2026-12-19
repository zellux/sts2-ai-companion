# Ironclad Benchmark V1

This is a held-out A0 evaluation suite. Keep every panel, trajectory, answer and derived example out of optimization. Use the same model checkpoint across panels. The reference is frozen F6 tier 87, migrated to input v2 for run generation. The legacy mechanics audit uses its original encoder. No F7 weights or training workers are required.

## What the six panels measure

| Panel | Size | Evaluation |
| --- | ---: | --- |
| A | 2,000 seeds | Run the candidate policy from reset on each reserved seed. Report victory and act completion with paired comparisons by seed. Seeds remain unplayed during generation. |
| B | 580 pairs | Mechanics v3, including partial synthetic counterfactuals. Compare the prescribed paired metrics. The frozen F6-87 summary reproduced the archived audit exactly. |
| C | 2,000 puzzles | Follow greedy actions to termination or the first incorrect move. Measure first action and entire solution separately. |
| D | 2,000 starts | Play from first combat decisions with actual run decks and resources. Measure survival and HP cost by encounter stratum. |
| E | 2,000 choices | Compare two specified actions on eight paired futures per root through the current act. |
| F | 1,000 states | Compare estimates of ultimate victory with eight continuations per state under the reference policy. |

The fixed run split uses 500 ordinary fights, 500 elites, and 250, 300 and 450 first-, second- and third-act bosses. Macro sampling covers 600 drafts, 400 route choices, 300 shops, 200 removals, 300 campfires and 200 events. The value panel has 300 sampled decisions, 200 combat states at up to 35% HP, 200 boss starts, 200 macro states and 100 actor–critic disagreements. Disagreements use a single exploratory hidden world and up to four high-probability moves with a last-head gap above 0.001. This selection favors diagnostic cases. Aggregate by stratum and cluster by source seed. Multiple roots from one seed are correlated.

## Tactical reference results

| Family | Count | First correct | Fully solved |
| --- | ---: | ---: | ---: |
| Immediate lethal | 400 | 264 | 185 |
| Survival | 300 | 282 | 264 |
| Four or more plays to lethal | 400 | 243 | 148 |
| Maximum damage while surviving | 300 | 208 | 67 |
| Two enemies | 200 | 138 | 107 |
| Pen Nib required | 200 | 121 | 72 |
| Headbutt followed by Pommel Strike | 200 | 82 | 0 |
| **Total** | **2,000** | **1,338** | **843** |

The complete solution rate is 42.15%. In 495 puzzles a correct opener was followed by a mistake. The last row is a narrow family requiring a non-Wound retrieval before drawing. Its zero score applies only to those fixtures. Every accepted route was reachable through the scoring tree, including mandatory discard selections. Each puzzle uses a distinct sorted hand with upgrades and excludes the old fixture hands. The engine enumerates player actions. Enemy attacks are fixed synthetic intents resolved by the tactical grader. This panel measures specific single-turn objectives. It cannot estimate the change in full-game win rate.

## Sampling and interpretation

Seed prefixes QB1FULL and QB1POOL are reserved in TrainingSeeds. Pool runs are partitioned by index modulo ten before selection. Remainders 0–5 feed D, 6–7 feed E and 8–9 feed F. Candidates are sampled within each run and distributed across seeds. The selector removes repeated encoded observations across D–F and matches against the local multi_v1 train, control, development and test roots and path observations. This check does not cover every historical online training observation. B intentionally reuses historical controls.

For a draft, compare the highest-probability card with skipping that same reward. Other decisions compare two high-probability eligible actions, including leaving the shop where available. Removal compares different card descriptions. Most removal decisions require entering the removal screen from an affordable shop. The extra action is recorded. The resulting estimate is conditional on entering that screen.

Each E record has 16 outcomes in world-major order, first move then second. Delta is the first move's mean act-clear rate minus the second's. A two-sided exact sign test uses only discordant binary pairs. The 0.05 threshold is exploratory, with no adjustment for 2,000 tests. Report unresolved ties and inconclusive results separately. Even a nominal result needs fresh confirmation before making a claim. The two actions do not exhaust the legal action space.

F uses the greedy reference action and remains on that policy to terminal. Its answers include all five root predictions, empirical victory rate and a nominal 95% Wilson interval. For another policy, these are off-policy diagnostics. Rerun continuations for on-policy calibration. Eight trials have limited precision, especially for rare outcomes.

Combat roots randomize hidden combat state before the first action. Each branch reseeds hidden run state at its first map, using matching seeds across E arms. Other screens retain the original hidden state until then. Branches ending before a map may share identical futures. World counts describe simulation effort and can overstate independent information. Censor a whole comparison if any branch exceeds the 1,200-step limit. Never count a timeout as a loss.

## Reproduction

Use the pinned checkout, local simulator dependencies, the matching tier-087.pt under target/v3weights, and the four original multi_v1 ready files. The manifest records engine, protocol, checkpoint and input corpus digests. Start in a fresh output directory for a new version. Existing per-seed files are resume caches for the same code and inputs.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo build --release --locked --features tactical --target-dir target/bench-tactical
.venv/bin/python -m sts2_rl.terminal_10m.bench_v1
.venv/bin/python -m sts2_rl.terminal_10m.bench_select
.venv/bin/python -m sts2_rl.terminal_10m.bench_tactics
.venv/bin/python -m sts2_rl.terminal_10m.bench_label
.venv/bin/python -m sts2_rl.terminal_10m.bench_publish
```

Under target/benchmark_v1, full.json holds A. The five B–F files use gzip JSON Lines. B includes target indices and C includes accepted routes for offline grading. Only feed observations to the policy. Use search_index.read_rows for D–F to restore integer card identities. To reconstruct a run, reset the seed, apply the first step actions from prefixes.jsonl.gz with encoder.advance on each transition, then apply extra. The E and F answer files join on fingerprint. They include move indices, world seeds, stopping phase, floor, steps, and individual outcomes. The public manifest hashes uncompressed file contents. Raw observations, answers and weights stay local.

## Generation audit

The local pool produced 1,100 trajectories. Two reached the 2,500-step cap and were excluded. Exact replay confirmed 5,000 distinct encoded roots across 651 combat, 220 macro and 219 critic source seeds, with no cross-panel seed overlap or matches to the 24,610 prior fingerprints. Of the 200 removal roots, 199 used the recorded shop intervention. The collection, selection and final replay/simulation counters total 5,581,313 checks and zero input errors. These counts include repeated observations.

All 32,000 E branches and 8,000 F branches reached their horizons. Of those, 1,184 E branches and 1,352 F branches ended without a map reseed. All reward comparisons passed the same-reward check after replaying mismatches. The uncompressed digests and per-stage counts are in [manifest.json](manifest.json).

| E stratum | Roots | Unequal observed rates | Nominal p below 0.05 |
| --- | ---: | ---: | ---: |
| Draft | 600 | 197 | 1 |
| Route | 400 | 187 | 3 |
| Shop | 300 | 93 | 0 |
| Removal | 200 | 71 | 0 |
| Campfire | 300 | 92 | 1 |
| Event | 200 | 71 | 0 |
| **Total** | **2,000** | **711** | **5** |

At least one pair disagreed in 810 roots. Opposite effects canceled in 99 of them. Of the five nominal signals, four favored the first move and one favored the second. The remaining 1,995 are unresolved. None can pass a Bonferroni threshold of 0.05/2,000 with only eight pairs. Use the panel to compare aggregate paired outcomes and increase replication on independent data before drawing conclusions about individual choices.

In F, 783 roots had both wins and losses. These included 247/300 sampled decisions, 113/200 dangerous states, 152/200 boss starts, 176/200 macro decisions and 95/100 disagreements. This describes variability under fixed-policy continuation. It does not establish that following the critic improves the policy.
