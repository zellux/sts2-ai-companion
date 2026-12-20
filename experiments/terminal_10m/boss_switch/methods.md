# Boss handoff experiment

## Selection and scope

The end-to-end arm uses F8 R52, the highest full-game point estimate on the [six-checkpoint comparison](../benchmark_v1/comparison.md) at 53.86% on the common 1,996 seeds. This interprets “End Turn” as the end-to-end policy from that evaluation. The training checkout at a3292e5 was running the It-17 F9 dual-trace trial from F8 R120. No promotion of that trial to the main evaluation policy was identified. R52 is a fixed historical reference. The results say nothing direct about the latest F9 weights or the live advisor.

The combat arm uses [It-09](../../it09_combat_package/manifest.json), a dedicated Ironclad combat policy with round-two search distillation, S2 seed 0. It won 74.07% against 69.95% for Stage 7G over [1,940 held-out development encounters](../../it09_combat/eval_dev_it09_frozen.json). That sample mixes bosses and elites across acts. It-09 is also the policy used in [It-15 combat search](../../it15_combat/README.md). Selection preceded the fresh paired results. F7 R180 is another full-run model.

- F8 uses the frozen v3 checkpoint with event offers, display state, combat previews, visible card identity tracking and five milestone heads. The compiled simulator registries, vocabulary hash, input version, head order and discount are checked. CPU FP32, eval mode, greedy, no training. The guard covers the legal candidate set and visible state including the cards and piles. The specialist uses the original stage7e-combat-v4 Stage2Encoder, scaling, masks and ONNX CPU model. The combat protocol and encoder match the local It-09 copies. Both consume bridge action indices directly with potion use enabled. Legal plays, targets, end turn, pick and finish selection are preserved.
- The specialist adapter returns control to F8 for excessive hand, enemy, action or potion counts, an unsupported type, or unrepresented hand, choice or potion identities. A search arm may still search from that fallback prior. The frozen encoder sees at most eight relic IDs and uses its trained legacy channels for out-of-vocabulary pile cards and powers. These limitations are counted independently of action fallback. Counts can overlap. F8's strict v3 input audit remains active alongside the frozen legacy model.
- All policy weights, engine and v3 protocol digests are in [results.json](results.json). No changes to the live router or training. The experiment stages a separate bridge with the existing local runs_step combat_seed hook, keeping v3 event observations and previews.

## Design

Use 2,000 fresh Ironclad A0 Overgrowth starts, BOSSSW1 followed by six decimal digits from 000000 through 001999. F8 greedily generates full reference runs, eight games per batch. Replay each prefix to the first Act 3 Boss decision. Verify the complete observed state hash and restore the same simulator slot including RNG for each arm. The entrance alone defines routing. The full combat continues through every selection and revival, including the Test Subject's 100, 200 and 300 HP forms. After the fight, F8 handles all remaining decisions through terminal. Runs without a final boss contribute zero to every full-game arm. Only final boss combat is changed in that estimate.

The first 128 fresh starts also supply independent local assessments of Acts 1 and 2. Restore the unmodified F8 trajectory after each probe. These outcomes stop at combat exit and do not contribute to the full-run contrasts. They cannot estimate a strategy switching all bosses.

Two search arms adapt the [It-15 information-set method](../../../python/sts2_rl/stage7_opt/infoset_search.py). At each decision, search if the highest prior is below 0.90 and the second exceeds 0.0001. Compare the two highest priors in four paired worlds for eight actions including the root. Follow each arm's own greedy actor inside its branches. Use the mean leaf score plus 0.02 times the root prior. A branch receives one for a win and zero for death. Unfinished branches use the sigmoid of the F8 victory head in both arms. This predicts discounted eventual victory at gamma 0.996, an imperfect proxy for local survival, particularly in the earlier-act probes. It-09's native value scale is not interchangeable with that head. The experiment does not combine critic scales. There is no HP penalty, wall-clock cutoff or perfect-information arm. No cross-arm compute parity beyond equal search rules and maximum nodes. Actor confidence and early exits change actual work.

Each simulated world uses the existing Combat::determinize method before the candidate move. It sorts then shuffles the unseen draw pile, replaces combat and monster RNG, and retains only the engine's noncombat streams for map and reward generation. The search nonce depends solely on the decision ordinal and world index. Neither the run seed nor actual future outcomes enter selection. World sampling can lose known top-deck information. The two alternatives share the same sampled world. Search stops on combat exit without scoring future rewards. Simulated decisions see visible observations, never private order.

Eight prior V1 starts checked baseline outcomes and action counts. Six reached the final boss. All 24 pilot continuations replayed step by step without search, matching every observation. Tests also vary synthetic seeds while holding the root observation fixed and compare the next actual draw with a no-search control. Formal runs are audited again by replaying the recorded moves in fresh simulators without a search call. Per-start pair differences take values −1, 0 or 1. Resample their empirical distribution 50,000 times with replacement for percentile intervals. Each stratum has at most one encounter per seed. Intervals are pointwise and exploratory. Full-game and fixed-entry rows reuse the same fights.

## Reproduction

Use the staged v3 runtime from bdfecd855563d629e93893af5966df9bc57f3e40 under target/compare363 as described in the [V1 comparison](../benchmark_v1/comparison.md), plus the original F8 R52 checkpoint. The private simulator dependencies must be present. Start in a clean experiment output directory for a new run. The stage command intentionally refuses to replace an existing runtime. Subsequent jobs reuse completed per-seed caches. All commands run on the Mac from the project root.

```sh
H=experiments/terminal_10m/boss_switch
export PYTHONPATH="$PWD/target/boss_switch/runtime/python"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python "$H/stage.py"
.venv/bin/python "$H/run.py" collect --tag QB1FULL --n 8 --workers 1
.venv/bin/python "$H/test_switch.py"
.venv/bin/python "$H/run.py" smoke --tag QB1FULL --n 8 --workers 3
.venv/bin/python "$H/run.py" collect --n 2000 --workers 5
.venv/bin/python "$H/run.py" matched --n 2000 --workers 12
.venv/bin/python "$H/early.py" --n 128 --workers 2
.venv/bin/python "$H/audit.py" --n 2000 --workers 4
.venv/bin/python "$H/report.py"
```

The actual run overlapped collection, early diagnostics and the first 512 starts (seven matching workers), then resumed with twelve. Latencies include policy and branch evaluation, excluding the real action step. Throughput uses summed per-fight worker time including real steps, excluding prefix replay and post-fight routing. Scheduling and thermal conditions affect timing. Local files in target/boss_switch contain actions, opening hashes, terminal outcomes, decision timings and override traces. The aggregate report preserves four-bit outcome counts in arm order, so the paired estimates can be reconstructed without raw snapshots.
