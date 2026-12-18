# F to F5 behavior audit and Mac Studio handoff

Snapshot on 2026-12-18. Open [the interactive audit](f5_player.html#behavior) directly in a browser. The controls compare stages, search cards and relics, expand all 13 points and export underlying counts. The findings below use the new sampled panel. The older R700 and R1107 sections on that page use separate games.

## Current task and status

The question is whether specific card and relic preferences explain the Act 3 Boss improvement. All collection, crossover, branch and confirmation jobs for this audit have finished. No research job remains running. Production training is separate and was not restarted. Do not schedule more 4090 work. Continue from the shared checkout at /home/zellux/projects/sts2-terminal-10m on the Mac Studio. No archive is needed.

The 13-stage sweep and 256-map confirmation are complete. The strongest signal is a better Boss entry state. No individual item is confirmed. The next open question is whether conserving potions earlier improves overall survival and victories. Existing results and raw files are listed below. Raw data live in ignored target directories on the shared filesystem.

## What changed

Ironclad A0 Overgrowth, 256 matched seeds per checkpoint, no search, 3,328 full games. R labels refer to F5 rounds only. F3a is the ancestor of F4. F3 at round 35 is a discarded side branch. Rates are percentages except deck size and bottle count. Low early Boss arrival counts make early conditional wins noisy.

| Stage | Rewards skipped | Heal vs smith | Act 1 deck | Optional elite A1 / A2 / A3 | Potion used in hallway | Bottles entering final Boss | Boss wins / entries | Run wins |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| F | 9.1 | 74.7 | 20.3 | 4.7 / 0.0 / 0.0 | 99.8 | 0.0 | 0/1 | 0.0 |
| F2 | 5.3 | 63.9 | 20.2 | 12.3 / 8.6 / 14.3 | 99.5 | 0.2 | 0/4 | 0.0 |
| F2b | 1.1 | 67.4 | 20.9 | 13.8 / 12.4 / 25.0 | 99.5 | 0.8 | 0/18 | 0.0 |
| F3a | 1.7 | 62.9 | 21.0 | 15.7 / 12.1 / 3.1 | 99.7 | 1.0 | 0/22 | 0.0 |
| F3 | 3.0 | 63.1 | 20.9 | 18.6 / 14.4 / 19.4 | 99.7 | 0.9 | 2/15 | 0.8 |
| F4 | 0.5 | 53.5 | 20.8 | 36.8 / 30.3 / 26.9 | 99.4 | 1.2 | 6/46 | 2.3 |
| R100 | 20.3 | 50.3 | 18.5 | 4.3 / 5.5 / 3.8 | 99.1 | 0.9 | 11/67 | 4.3 |
| R300 | 21.6 | 57.0 | 18.9 | 29.5 / 11.3 / 3.5 | 99.1 | 1.0 | 34/116 | 13.3 |
| R700 | 27.9 | 51.0 | 18.6 | 34.8 / 10.1 / 2.3 | 86.2 | 1.0 | 47/151 | 18.4 |
| R960 | 27.3 | 48.2 | 18.6 | 32.2 / 9.3 / 2.0 | 80.5 | 1.1 | 54/179 | 21.1 |
| R980 | 24.3 | 51.9 | 18.9 | 29.5 / 9.9 / 0.5 | 80.3 | 1.1 | 59/179 | 23.0 |
| R1100 | 23.0 | 53.1 | 19.0 | 37.8 / 15.9 / 6.3 | 64.9 | 1.4 | 65/179 | 25.4 |
| R1220 | 24.5 | 53.3 | 18.7 | 31.0 / 15.6 / 5.9 | 50.1 | 1.6 | 75/182 | 29.3 |

- F4 to R100 saw skips rise from 0.5% to 20.3%. The first-act deck shrank from 20.8 to 18.5 cards, mostly skills. Shrug It Off fell from 42.7% to 5.1%. Anger and Shrug It Off co-occurred in 30/203 versus 0/216 decks. R1220 averaged 12.4 attacks, 5.1 skills, 0.7 powers and 2.8 upgraded cards.
- Some neglected options were once common. Fiend Fire fell from 35/53 in F4 to 1/82 in R1220. Inflame upgrade priority climbed from 13.8% at R100 to 68.3% at R700. Fight Me! upgrades rose from 60.5% at R1100 to 90.2% at R1220. At half HP or lower, R1220 healed 213/213 times when both options were available.
- The long-term change is preparation. R960 to R1220, ordinary fight use fell from 80.5% to 50.1% while Boss fight use stayed near 91%. The share arriving with at least one potion rose from 70.4% to 83.0%. Iron Wave and Twin Strike co-occurred in 5.0% versus 12.8% of Act 1 decks. Co-occurrence depends on marginal frequencies and does not establish synergy.

## Which changes explain the curve?

Training Boss conversion was 31.7% in R941–960, 37.0% in R961–980, 34.4% in R981–1000 and 41.0% in R1201–1220. The short jump is less clear on separate maps. R960 and R980 reached 179 Boss fights each and won 54 and 59. In 140 shared arrivals, fixing the R980 combat model and switching to R980 entries changed wins by +1.2 percentage points (95% interval −6.9 to +9.3).

The longer comparison is clearer. Restore each trajectory at the first Act 3 Boss decision and replay three sampled continuations per arm. Frozen combat models receive the same entry within each row. Columns are win percentages.

| Entry origin | Entries | R960 combat | R1220 combat | R1220 without active potion use |
|---|---:|---:|---:|---:|
| R960 | 179 | 33.3 | 35.0 | 26.6 |
| R1220 | 182 | 47.1 | 42.9 | 30.0 |

On the 141 maps where both reached the Boss, switching entry origin from R960 to R1220 improved results by +11.35 points [3.55, 19.39] with R1220 combat and +14.89 [6.38, 23.65] with R960 combat. Entries include deck, relics, HP, potions and RNG. This is conditional on joint survival. On all 182 R1220 entries the older fighter even led by 4.21 points [0.55, 8.06]. Blocking active potion actions reduced the entry advantage by 4.49 points [−1.18, 10.17]. This measures access to active potions, not an intervention on earlier conservation decisions.

### First-offer interventions

From a verified save, take the item or sample the same policy among the remaining choices in that reward group, including explicit skip when available. For an Ancient, choose another offered relic. Continue with the same checkpoint for two paired draws per map. Report full-run wins from these offers, with paired 95% intervals in percentage points. Terminal victories include failures to reach the Boss in the denominator.

| Checkpoint and candidate | Maps | Alternative | Take | Difference |
|---|---:|---:|---:|---:|
| R980 Stampede | 102 | 20.1% | 28.9% | +8.8 [1.5, 16.7] |
| R980 Stampede, independent confirmation | 97 | 22.7% | 25.8% | +3.1 [−3.6, 9.8] |
| R1220 Hellraiser | 74 | 41.9% | 45.3% | +3.4 [−4.7, 11.5] |
| R980 Pael's Flesh | 31 | 19.4% | 19.4% | 0.0 [−12.9, 12.9] |

The exploratory candidates were selected after inspection. Only Stampede received a separate confirmation panel, 256 R980 runs with 97 eligible maps. Its raw draft rate rose from 50.0% to 65.6% on the original panel. Holding menus and states fixed in confirmation, conditional choice probabilities rose from 52.7% to 57.3%. Weighting each paired outcome difference by the corresponding probability shift gave +0.33 points [−1.13, 2.44] among these menus. This local estimate holds the alternative and downstream policy fixed. No single tested item reliably explains the jump. Hellraiser rose from 3/79 at R960 to 42/83 at R1220. Orrery went from 0/19 to 15/20 listed shop opportunities between R1100 and R1220. The latter sample is small.

## How to continue on Mac Studio

Read the existing files from the shared repository root. For optional reanalysis use a Mac-local Python 3.11 environment with NumPy and SciPy 1.11 or later. These two analyses require no GPU, checkpoint, game installation or simulator.

```sh
python3 python/sts2_rl/terminal_10m/behavior_stats.py F F2 F2b F3a F3 F4 R100 R300 R700 R960 R980 R1100 R1220
python3 python/sts2_rl/terminal_10m/behavior_intervals.py
```

The first command refreshes target/behavior_f2/stats.json. The HTML contains a frozen copy. Arrays h and d give sums and denominators in stage order. sig maps contrast indices to difference, lower and upper 95% limits and adjusted q, in raw units. Logs in target/behavior_f2 and target/behavior_holdout use one JSON line per game with checkpoint and map key, outcome, remaining potions, action indices and decision records. Cross files contain outcomes by entry source, seed and fighter. Branch files list alternative then take, each with arrival and win indicators. The confirmation shift file holds the paired probabilities.

For fresh simulation, use the full repository, simulator and the desired tier checkpoints. The collectors here used CUDA BF16 and need a CPU or MPS device adaptation and replay check on Apple Silicon. The F5 paths are target/terminal_10m_f5/tier-{960,980,1100,1220}.pt. Do not point experiments at the live training output. GPU reproduction in a clean output tree with PYTHONPATH=python uses these modules under sts2_rl.terminal_10m in order.

```text
behavior_collect --stages R960 R980 R1100 R1220 F F2 F2b F3a F3 F4 R100 R300 R700
behavior_cross --stages R960 R980
behavior_cross --stages R960 R1220 --block
behavior_branch
behavior_collect --stages R980 --offset 10000 --out target/behavior_holdout
behavior_branch --confirm target/behavior_holdout
```

Suggested next test on the Mac after device validation: randomize ordinary-fight potion availability before the last act, retain normal Boss behavior and measure survival and total victories from all starts. Stratify by boss, HP and potion type. Use new maps for a larger Stampede replication. No change to training or its rewards is implied.

## Counting and uncertainty

Each checkpoint uses FBEHAV0–255 in two batches with Torch seeds 34178 and 34179. Confirmation adds 10000 to both offsets. Same maps do not imply identical later encounters. Reward denominators count resolved menus once per ID including skipped menus. Upgrade denominators count explicit upgrade selections with that ID among candidates, including events. Rest ratios count heal versus smith selections. Optional elites require an immediate non-elite alternative. First-act decks are recorded on reaching the Act 2 Ancient before choosing, excluding earlier losses. Pairs are distinct nonstarter IDs present together, counting one per deck. Potion use is conditional on having a legal use during the fight, counted once per act and floor. Shop counts deduplicate listed purchases by run and floor.

The viewer uses map-clustered ratio influence estimates with paired normal tests, at least 30 contributing maps per side and at least 12 pooled positive and negative outcomes for proportions. Benjamini–Hochberg correction within each metric family and contrast controls the screening threshold at q ≤ 0.05. No adjustment over all contrasts. Interventions use 10,000 map-level bootstrap draws with repeats kept together. Nominal intervals do not adjust for selection or the many exploratory comparisons.
