# Iteration 14 · Three further rounds of online expert iteration

## Stopped early

The full schedule below was cancelled during B’s first collection. No F or H collection was started. Retain the original plan as a record. The replacement screen is documented in [It-14 short screen](../it14_screen/plan.md).

## Question

Can a weaker KL anchor recover from the first-round loss and surpass the stronger anchor over three further updates? B, F and H start from the corresponding It-13 students (21.40%, 20.40% and 18.98% on S12DEV). Keep It-12 (22.58%) as the reference. These arms share historical initialization and selection biases. The experiment cannot establish that the influence of a historical reward has disappeared.

## Update loop

Each arm uses its previous student for candidate probabilities, rollouts, initialization and KL targets. The KL coefficients are B 1.0, F 0.3 and H 0.0. All parents now support swaps, so their KL covers all legal actions. Keep the It-09 combat policy, conservation rule, It-11 value network and existing hard-label gate. Use four epochs, Adam learning rate 0.00005, batch size 256, seed 0 and override weight 3.

Each round uses 3,000 fresh common seeds S14R1-0 through S14R1-2999, then S14R2- and S14R3-. Search four floors in 12 shared worlds per candidate. Play the resulting choice online. The three trajectories can diverge. Unlike It-13's fixed-trajectory replay, online sampling uses a 10% chance to audit confident choices without reallocating third candidates. Sample up to two distinct alternatives with the same 50% uniform mixture. Always consider swaps and up to three ordinary choices when swaps are available. Include all candidates on other potion reward screens. Leave heuristic-only screens with the heuristic. Budgets match per candidate and per run count. Actual numbers of candidates and decisions vary by policy.

## Outcomes

- Compare round-three F and H with B on the same 6,000 S12DEV seeds. Report all three rounds and paired changes against each parent. Timeouts count as losses. Intervals are nominal paired bootstrap intervals on a reused development set with one training seed. Check any promotion separately on fresh seeds.
- Report Act 1 removals with both unupgraded Strike and Defend available. Measure first-choice changes and average action entropy on the same 17,603 It-13 validation observations. Entropy includes identical card copies. Neither metric alone demonstrates stronger play.
- Compare each search trajectory with its own parent playing without search on the same 3,000 collection seeds, before the update. Treat this as a search diagnostic, separate from student generalization.

## Original execution (cancelled)

Run from the repository root. The first command tests two short rounds in a separate directory. The second runs or resumes the full experiment. A file lock prevents concurrent writers. Completed shards are reused after configuration and parent hash checks. Every trained student must pass ONNX top-choice parity before the next stage.

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.optim.it14_loop --smoke
PYTHONPATH=python caffeinate -i .venv/bin/python -m sts2_rl.optim.it14_loop >> experiments/it14_online/pipeline.log 2>&1
```

Each round writes rN/paired.json and arm-specific reports and packages under rN/b, rN/f and rN/h. Keep checkpoints, shards, logs and completion markers local.
