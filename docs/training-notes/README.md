# Training notes and source archive

[Read the Chinese blog](../research.html#story) · [Original draft through R1203](../sts2-training-story.zh.md) · [Research index](../research.html#evidence)

## Leave a note

Add a file here such as `2026-12-19-f7-event-offers.md`. A few lines are enough. What surprised you? What did you change or compare? Give the run, sample size, metric and a relative link to the report. Mention alternative explanations or a useful next test. Failed attempts and open questions are welcome. Keep private data out.

Commit your file independently. Leave this index and the blog untouched. The blog thread can find new notes with `git log --oneline -- docs/training-notes/`, check the evidence and combine several notes into one chapter. Leave notes in place even after publication.

## Chronological training log

Read from top to bottom. The checkpoint column identifies the latest saved model when the summary was recorded. The evidence column identifies the rounds actually analyzed. F8 arm C continues F7 v3 R363 with a fresh round counter.

| Recorded (UTC−08:00) | Checkpoint | Evidence | Finding |
|---|---|---|---|
| 2026-12-19 11:42:05 | F8 R17 | F5–F7 windows and F8 R1–9 | [Steadier value loss did not prevent frequent KL stops](2026-12-19-f8-kl-early-stops.md) |
| 2026-12-19 11:42:21 | F8 R17 | F7 v3 R347–363 and F8 R1–17 | [More gradient samples per second, one additional fixed-seed win](2026-12-19-f8-r017-sample-usage.md) |
| 2026-12-19 12:45:38 | F8 R50 | F7 v3 R314–363 and F8 C R1–50 | [More samples reached PPO per hour while fewer games finished](2026-12-19-f8-r050-timing.md) |
| 2026-12-19 12:59:29 | F8 R56 | F8 C frozen R40, timed during R55–57 | [Larger inference batches reduced rollout time](2026-12-19-f8-r056-rollout.md) |
| 2026-12-19 13:14:53 | F8 R64 | F8 C R58–62 vs R63–64 | [Production collection reached 5,559 decisions per second](2026-12-19-f8-r064-rollout-switch.md) |
| 2026-12-19 13:16:24 | F8 R65 | F8 C R1–65 and greedy R0/20/40/60 | [Sampled wins stayed near 49%](2026-12-19-f8-r065-trend.md) |
| 2026-12-19 14:28:22 | F8 R112 | F8 C R100–110 bank, R109–110 probe, R110 dev and R103–112 training | [Choice changes varied by decision type](2026-12-19-f8-r112-ppo.md) |
| 2026-12-19 14:41:51 | F8 R120 | F8 C R94–113, R100–110 bank and R109–110 probe | [Testing longer credit assignment for victory](2026-12-19-f8-r120-dual-gae.md) |
| 2026-12-20 11:36:00 | F8 v5 R0 | v4 R40 offline migration, v4 R100 intended parent | [Continue the last v4 checkpoint with corrected public observations](2026-12-20-f8-v5.md) |
| 2026-12-20 12:01:00 | F8 v5 R0 | v4 R40 candidate coverage and v5 packed rollout | [Full-belt actions and macro candidate coverage](2026-12-20-f8-v5-candidates.md) |
| 2026-12-22 16:55:00 | F10 R1225 | Idle 4090 replay of R1225, production timing R1201–1225 | [Padding long action lists separately cut a full update from 70 to 50 s](2026-12-22-f10-r1225-wide-rows.md) |

## Historical sources

This snapshot groups existing reports in place to preserve their links to data and code. New notes need no registration.

[Roadmap](../roadmap.md) · [Simulator comparison](../simulators.md) · [Training diary and benchmarks](../tutorial-rl-from-scratch.md) · [Interactive Wiki](../tutorial-rl-from-scratch.html) · [F5 dashboard at R880](../training.html) · [Advisor](../coach.md)

### Foundation and early optimization

- [M1 & M2 Training and Evaluation Report (Stage 1)](../../experiments/m2_summary.md) · `m2_summary.md`
- [Stage 2 Complex Combat Training and Evaluation Report](../../experiments/stage2_summary.md) · `stage2_summary.md`
- [Stage 3 Cross-Language Parity & Latency Report (Python ↔ C#)](../../experiments/stage3_parity/summary.md) · `stage3_parity/summary.md`
- [Stage 4 Full-Run Act 1 Benchmark (test, N=140 seeds, Ironclad A0)](../../experiments/stage4_fullrun/summary.md) · `stage4_fullrun/summary.md`
- [Stage 5 Progressive Macro RL Benchmark (test, N=140 blind Act 1 seeds, Ironclad A0)](../../experiments/stage5_macro/summary.md) · `stage5_macro/summary.md`
- [Stage 6 End-to-End 3-Act Full-Run Baseline (N=100 Blind Seeds · Ironclad A0)](../../experiments/stage6_3act/summary.md) · `stage6_3act/summary.md`
- [Iteration 1 · Multi-Act Combat RL Fine-Tuning Report (Act 1 + Act 2 Hive + Act 3 Glory)](../../experiments/stage7a_multiact_eval/summary.md) · `stage7a_multiact_eval/summary.md`
- [Stage 6 Fair Information-Set Search Report (`Combat::determinize`)](../../experiments/stage7a_search/summary.md) · `stage7a_search/summary.md`
- [Iteration 2 · Fair Determinized Information-Set Search Report (Multi-Act & 3-Act Runs)](../../experiments/stage7b_search/summary.md) · `stage7b_search/summary.md`
- [Iteration 3: `?` Event Semantics + Act 2/3 Boss & Late-Game Power Vocabulary](../../experiments/stage7c_semantics/summary.md) · `stage7c_semantics/summary.md`
- [Iteration 4: Late-Game Scaling, Deck Discipline & Act 2/3 Boss Mastery](../../experiments/stage7d_scaling/summary.md) · `stage7d_scaling/summary.md`
- [Iteration 5: Zero-Blindspot 305-Relic Vocab + Strike-vs-Defend Precision](../../experiments/stage7e_eval/summary.md) · `stage7e_eval/summary.md`
- [Iteration 6: Loop-Proof Campfire Shaping + Hooked Max-Energy Bridge](../../experiments/stage7f_eval/summary.md) · `stage7f_eval/summary.md`

### Later optimization

- [Iteration 9 Summary · Search Distillation & Combat-First Freeze](../../experiments/it09_final/summary.md) · `it09_final/summary.md`
- [Iteration 10 Summary · Deck × Relic Combinations, Act 3 Boss Potential & Oracle Ceiling](../../experiments/it10_final/summary.md) · `it10_final/summary.md`
- [Iteration 11 Summary · Macro Search & Run-Value Distillation](../../experiments/it11_final/summary.md) · `it11_final/summary.md`
- [Iteration 12 pilot — distilling final Boss search into F5](../../experiments/it12_boss_distill/README.md) · `it12_boss_distill/README.md`
- [F5 tier 533 paired inference search evaluation](../../experiments/it12_boss_distill/paired_533.md) · `it12_boss_distill/paired_533.md`
- [Iteration 12 diagnostic · Removing a reward can leave the learned bias intact](../../experiments/it12_diag/removal_bias.md) · `it12_diag/removal_bias.md`
- [Iteration 13 · Weak encounter pools and exploration](../../experiments/it13_diag/plan.md) · `it13_diag/plan.md`
- [Iteration 14 · Three further rounds of online expert iteration](../../experiments/it14_online/plan.md) · `it14_online/plan.md`
- [It-14 short screen](../../experiments/it14_screen/plan.md) · `it14_screen/plan.md`
- [It-15 · Combat search and potion use](../../experiments/it15_combat/README.md) · `it15_combat/README.md`

### Rules and paired tests

- [F5 to F6 mechanics comparison](../../experiments/terminal_10m/mechanics_lineage/README.md) · `terminal_10m/mechanics_lineage/README.md`
- [Mechanics Benchmark](../../experiments/terminal_10m/mechanics_lineage/benchmark.md) · `terminal_10m/mechanics_lineage/benchmark.md`
- [Mechanics Benchmark v1](../../experiments/terminal_10m/mechanics_v1/README.md) · `terminal_10m/mechanics_v1/README.md`
- [Mechanics Benchmark](../../experiments/terminal_10m/mechanics_v1/benchmark.md) · `terminal_10m/mechanics_v1/benchmark.md`
- [Index](../../experiments/terminal_10m/mechanics_v1/index.html) · `terminal_10m/mechanics_v1/index.html`
- [Mechanics Benchmark v2](../../experiments/terminal_10m/mechanics_v2/README.md) · `terminal_10m/mechanics_v2/README.md`
- [Mechanics Benchmark](../../experiments/terminal_10m/mechanics_v2/benchmark.md) · `terminal_10m/mechanics_v2/benchmark.md`
- [Mechanics benchmark v3](../../experiments/terminal_10m/mechanics_v3/README.md) · `terminal_10m/mechanics_v3/README.md`
- [Mechanics Benchmark](../../experiments/terminal_10m/mechanics_v3/benchmark.md) · `terminal_10m/mechanics_v3/benchmark.md`
- [Index](../../experiments/terminal_10m/mechanics_v3/index.html) · `terminal_10m/mechanics_v3/index.html`

### Inputs and later runs

- [F6 live input audit, 2026-12-18](../../experiments/terminal_10m/f6-live-audit.md) · `terminal_10m/f6-live-audit.md`
- [F6 — Visible state and identity](../../experiments/terminal_10m/f6.md) · `terminal_10m/f6.md`
- [F6 self-target encoding audit](../../experiments/terminal_10m/f6_self_target.md) · `terminal_10m/f6_self_target.md`
- [F7 visible event offers (input v3)](../../experiments/terminal_10m/f7_event_offers.md) · `terminal_10m/f7_event_offers.md`
- [Terminal input coverage and F6 resume](../../experiments/terminal_inputs_v2/README.md) · `terminal_inputs_v2/README.md`

### F5 behavior and evaluation

- [F to F5 behavior audit and Mac Studio handoff](../../experiments/terminal_10m/behavior_handoff.md) · `terminal_10m/behavior_handoff.md`
- [F5 training progress, failure distribution and compute options](../../experiments/terminal_10m/f5_analysis.md) · `terminal_10m/f5_analysis.md`
- [Attack preview audit and F5 R1757 sensitivity](../../experiments/terminal_10m/f5_attack_previews.md) · `terminal_10m/f5_attack_previews.md`
- [F5 tier 433 pre-Boss identity ablation](../../experiments/terminal_10m/f5_boss_ablation.md) · `terminal_10m/f5_boss_ablation.md`
- [F5 combat history training log](../../experiments/terminal_10m/f5_history.md) · `terminal_10m/f5_history.md`
- [F5 Overnight](../../experiments/terminal_10m/f5_overnight.html) · `terminal_10m/f5_overnight.html`
- [F5 Patterns](../../experiments/terminal_10m/f5_patterns.html) · `terminal_10m/f5_patterns.html`
- [F5 Player](../../experiments/terminal_10m/f5_player.html) · `terminal_10m/f5_player.html`
- [F5 and human Ironclad advice](../../experiments/terminal_10m/f5_player.md) · `terminal_10m/f5_player.md`
- [F5 R1220 early potion pilot on Mac Studio](../../experiments/terminal_10m/f5_potion_pilot/README.md) · `terminal_10m/f5_potion_pilot/README.md`
- [R1757 with corrected bridge previews](../../experiments/terminal_10m/f5_preview_fix.md) · `terminal_10m/f5_preview_fix.md`
- [F5 R1757 across Ascensions 0–10](../../experiments/terminal_10m/f5_r1757_a4_a10.md) · `terminal_10m/f5_r1757_a4_a10.md`
- [F5 R1757 at Ascensions 0–3](../../experiments/terminal_10m/f5_r1757_ascension.md) · `terminal_10m/f5_r1757_ascension.md`
- [F5 directed reward preference scan](../../experiments/terminal_10m/f5_scan.md) · `terminal_10m/f5_scan.md`
- [Skill History](../../experiments/terminal_10m/skill_history.html) · `terminal_10m/skill_history.html`

### End-to-end baselines, curriculum and throughput

- [Act 3 Boss PPO pilot](../../experiments/terminal_10m/a0_boss_ppo.md) · `terminal_10m/a0_boss_ppo.md`
- [Scaling the Act 3 training pool](../../experiments/terminal_10m/a0_pool2k.md) · `terminal_10m/a0_pool2k.md`
- [Terminal PPO Progress and the A0 Victory Milestone](../../experiments/terminal_10m/a0_ppo_progress.md) · `terminal_10m/a0_ppo_progress.md`
- [Adaptive full-run PPO learning curve](../../experiments/terminal_10m/adaptive_curve.md) · `terminal_10m/adaptive_curve.md`
- [Arm D · Full games and repeated continuations](../../experiments/terminal_10m/branch_sampling.md) · `terminal_10m/branch_sampling.md`
- [F4 collection throughput on the RTX 4090](../../experiments/terminal_10m/collection_throughput.md) · `terminal_10m/collection_throughput.md`
- [Arm F · Learning from scratch with a floor curriculum](../../experiments/terminal_10m/floor_curriculum.md) · `terminal_10m/floor_curriculum.md`
- [Arm E · Self-Generated Success Replay](../../experiments/terminal_10m/success_replay.md) · `terminal_10m/success_replay.md`
- [Terminal-reward Transformer v1 for Ironclad A0](../../experiments/terminal_10m/summary.md) · `terminal_10m/summary.md`
- [A tenfold target for single-GPU end-to-end training](../../experiments/terminal_10m/throughput_redesign.md) · `terminal_10m/throughput_redesign.md`
