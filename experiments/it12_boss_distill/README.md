# Iteration 12 pilot — distilling final Boss search into F5

17 December 2026. This exploratory experiment ran alongside [F5 training](../terminal_10m/f5_analysis.md). No student replaced the live policy. The strongest fit reproduced all five changed training choices and none of the five changed probe choices. All three students preserved the baseline's exact win/loss outcomes across 30 probe fights.

## Training data and algorithm

F5 tier 520 sampled 128 Ironclad A0 runs from the training namespace. We used all Act 3 Boss arrivals, 45 from S6TR81000–81063 for fitting and 30 from S6TR81064–81127 for probing. The probe panel was reused for diagnostics. It is separate from the Stage 6 development and blind splits. These outcomes are conditional on reaching a fixed fight with a particular deck and HP. They do not measure full-run win rate.

## Architecture and engineering

[Search](../../python/sts2_rl/optim/it12_boss_search.py) replays every prefix and verifies the complete entry state. At each search point the two highest-probability legal actions share four determinized worlds with randomized hidden draws and RNG. After the candidate action, frozen F5 plays greedily for up to 120 further actions. Search takes the higher win count, retaining the baseline on ties or incomplete comparisons. All 466 comparisons completed. Search worlds use the same random seed schedule across shards. The live combat proceeds separately with the chosen action.

Opening search covers the first three non-forced actions. Spaced search starts at zero-based action 4 and checks every eight actions, skipping forced decisions and stopping after six comparisons. Both timing and budget changed. The observed differences cannot isolate either factor.

## Loss, update loop and debugging diary

[Offline fitting](../../python/sts2_rl/optim/it12_boss_distill.py) initializes each student from tier 520. It updates only the final Transformer block and policy head with full-batch AdamW. The objective adds cross-entropy weighted by absolute win-count difference (normalized by total weight) to mean KL from the frozen policy to the student across all valid roots. Ties only constrain drift. Gradient norm is clipped to 1. There is no PPO update or hand-coded combat reward in this pilot.

Opening search yielded 124 ties in 135 training decisions. Spreading the budget yielded five changes but lost two training fights that the baseline won. After 12 updates at 2e-5 neither student adopted a changed training action. A diagnostic 96 updates at 1e-4 fit all 13 decisive spaced training labels, including all five changes. Mean probability of those five actions rose from 1.26% to 90.80%. On changed probe labels the mean fell from 7.43% to 3.73%.

## Benchmarks and replays

| Search | Split | Decisions | Unequal win counts | Changed actions | Baseline wins | Search wins | Gained / lost |
|---|---|---:|---:|---:|---:|---:|---:|
| Opening | Train | 135 | 11 | 2 | 11/45 | 12/45 | 1 / 0 |
| Opening | Probe | 90 | 10 | 7 | 7/30 | 8/30 | 1 / 0 |
| Spaced | Train | 140 | 13 | 5 | 11/45 | 9/45 | 0 / 2 |
| Spaced | Probe | 101 | 7 | 5 | 7/30 | 9/30 | 2 / 0 |

| Student | Changed training labels matched | Changed probe labels matched | Probe wins without search |
|---|---:|---:|---:|
| [Opening](search-student.json) | 0/2 | 0/7 | 7/30 |
| [Spaced](spread-student.json) | 0/5 | 0/5 | 7/30 |
| [Spaced fit check](spread-fit-check.json) | 5/5 | 0/5 | 7/30 |

Teacher gains were small and inconsistent. Four worlds give coarse labels. Before scaling distillation, check whether candidate preferences persist on independent additional worlds and evaluate the teacher on fresh entries. Include both rescued and regressed fights. A stronger student would also need full-run evaluation because the final shared block affects other tasks.

## Export status

All three local PyTorch weight files reloaded with five value heads, finite parameters and matching hashes. They contain inference weights only. ONNX export and parity remain untested because the pilot produced no demonstrated student improvement.

## Reproduction

Run from the repository root with the release bridge, a CUDA device and a fresh output directory. The JSON reports record the tier 520 SHA-256. Keep generated shards and weights under target.

```bash
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
d=target/it12_replay
w=target/terminal_10m_f5/tier-520.pt
$py -m sts2_rl.terminal_10m.collect_boss --checkpoint "$w" --out-dir "$d/entries" --start 81000 --shards 2 --processes 1 --size 64 --workers 32
for shard in 81000 81064; do
  $py -m sts2_rl.optim.it12_boss_search "$w" "$d/entries/$shard.json" "$d/search-$shard.json"
  $py -m sts2_rl.optim.it12_boss_search "$w" "$d/entries/$shard.json" "$d/spread-$shard.json" --stride 8 --skip 4 --budget 6
done
for arm in search spread; do
  $py -m sts2_rl.optim.it12_boss_distill "$w" "$d/$arm-81000.json" "$d/$arm-81064.json" "$d/entries/81064.json" "$d/$arm-student"
done
$py -m sts2_rl.optim.it12_boss_distill "$w" "$d/spread-81000.json" "$d/spread-81064.json" "$d/entries/81064.json" "$d/spread-fit-check" --epochs 96 --lr 0.0001
```

## Single RTX 4090 follow-up — preference stability

The [recheck](../../python/sts2_rl/optim/it12_recheck.py) ran locally on one RTX 4090 alongside F5. All 19 changed choices from 16 distinct seeds reproduced their exact saved states. For each, both candidates faced the same 32 fresh determinized worlds, disjoint across decisions and from the original four worlds. The frozen tier 520 policy played each branch greedily. All 1,216 branch simulations completed. The [decision records](recheck.json) list baseline wins first and alternative wins second.

| Original alternative advantage | Decisions | Still ahead | Tied | Reversed |
|---|---:|---:|---:|---:|
| 1 win in 4 | 12 | 8 | 2 | 2 |
| 2 wins in 4 | 6 | 5 | 1 | 0 |
| 4 wins in 4 | 1 | 1 | 0 | 0 |
| All changed decisions | 19 | 14 | 3 | 2 |

Both reversals started with a one-win margin. Several retained leads are only one or two wins in 32. This exploratory check conditions on a prior change and pools both pilot splits. It measures preference direction at individual states. It cannot estimate the impact of applying search across whole fights or establish a threshold for reliable labels. No probe outcomes were used to update weights. Keep the next training and evaluation runs on the local 4090.

After the pilot commands above, run the following once in the same shell.

```bash
$py -m sts2_rl.optim.it12_recheck "$w" "$d" "$d/recheck.json"
```

See the [tier 533 paired full-run evaluation](paired_533.md) for the subsequent 500-map comparison of inference search against greedy F5.
