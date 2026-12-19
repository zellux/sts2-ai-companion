# Final Boss combat benchmark v1

[Results](benchmark.md) · [Paired outcomes and provenance](report.json)

## Question

How often can a policy finish the same final fight, and how many of its losses have a demonstrated winning continuation? All checkpoints inherit the same Ironclad A0 Overgrowth opening state for each fight. Only the policy from the first Act 3 Boss decision onward changes. This isolates final combat on the distribution reached by F7 R340. Earlier models may encounter unfamiliar builds. Comparing checkpoints measures the combined effects of learned weights and their native observations.

## Protocol

F7 R340 plays greedily from the start on 128 maps named by appending decimal indices 0 through 127 to `BOSSTESTV1`. We retain **all** 107 arrivals, including eventual wins. A replay of each prefix must reproduce the full opening observation hash. The bridge saves the underlying simulator state including RNG, then restores it before each attempt. Future information stays outside the policy. The encoder tracks visible card identities within each fight.

Each checkpoint plays one greedy continuation and three independent action draws per entry. Draws use Python Random seeded by the map name, a hyphen and the draw number from 1 through 3. The draws are paired across policies. Sampling changes the action sequence and can change subsequent random events. All attempts from one map form one statistical unit. The 21 early losses contribute zero wins to every estimate per start.

- **Greedy** is the main single-attempt metric. Sampled measures sensitivity to drawing from the policy.
- **Union** counts an entry if any of the four attempts won. It measures solutions observed under a fixed budget. Choosing the winner requires hindsight. A stronger search could find solutions outside these four attempts.
- **Other rescues** are wins by another tested checkpoint where the last checkpoint lost all four attempts. The number depends on the roster.
- **Unresolved** means all 28 attempts lost. A better policy could still win. Inferring a macro error requires separate interventions before the fight.

All policies use five value heads and CPU float32 inference. F5 and F6 use their historical v1 layouts, including their original fallback channels. F6 enables identity features. F7 uses guarded v3 with event offers. The benchmark verifies the compiled simulator registries, checkpoint metadata and strict state shapes, then audits each observation before policy inference, including unchosen candidates. An input error aborts the batch. Counts exclude deterministic replay of already checked prefix actions. The evaluation does not train models or export ONNX.

## Reproduction

Use the repository root with the matching local checkpoints, simulator sources and Python environment. Run the following commands in the same shell.

```sh
export PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
set -- F5-100 F5-700 F5-1800 F6-210 F7-260 F7-340 F7-360
.venv/bin/python -m sts2_rl.terminal_10m.boss_bench --stages "$@"
.venv/bin/python -m sts2_rl.terminal_10m.boss_report --stages "$@" --out target/boss_bench/report
```

To add a checkpoint, pass just its stage to the runner, then include it at the end of the full list for the reporter. Preserve the source, batch size, seeds, attempt count and inference settings. Compare entry hashes across environments before interpreting deltas. Keep a separate output directory for a new panel or changed simulator. Use fresh maps for confirmation after selecting policies here.

The private cache under `target/boss_bench` holds action prefixes and resumable results. The portable JSON stores each entry as [seed, encounter, observation SHA-256, HP at least 75%, at least two potions]. Each model has one four-character outcome per entry in matching order, greedy first, then draws 1–3. A one indicates victory. To reproduce just the tables from the JSON, call `boss_report.table(json.loads(path.read_text()))`.

## Findings

Greedy conversion rose from 35/107 at F5 R100 to 60/107 at F5 R1800 and 67/107 at F7 R360. Between F7 R260 and R360, seven maps flipped each way. The paired interval for that difference spans −6.5 to +6.5 percentage points. These data support a large early improvement and leave the recent trend uncertain.

Of 40 greedy losses at F7 R360, 11 had a win among its own three draws. Eight of those won only once. Sampling also dropped at least one attempt on 20 of the 67 greedy wins. Across the three draws there were 14 gains and 33 losses against greedy. Replacing greedy with random sampling would hurt on this panel. A practical search must select better actions without access to the outcome and must count regressions on previously won fights.

Six more losses had a win only under another checkpoint. Together the 17 demonstrated alternatives include nine Test Subject, seven Queen and one Aeonglass. Prioritize the first two encounters in combat search experiments, retaining every start in evaluation. The other 23 losses remain unresolved. To separate weak preparation from missed lines, vary pre-fight decisions in paired runs while holding the finisher fixed. Neither these results nor the small low-potion subgroup can assign a causal share of losses to macro play.

A separate process repeated F7 R360 greedy and draw 1 on the first 27 entries. All 54 outcomes and both decision totals matched. The tables count each attempt once.
