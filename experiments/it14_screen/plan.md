# It-14 short screen

The full schedule was stopped after 73 complete shards of B's first collection. Select shard IDs 0 through 69, the first half of the scheduled IDs. This excludes later completions without selecting by outcome. These 1,530 runs have no timeouts. They contributed 94,752 decisions, split by run into 85,660 training and 9,092 validation examples.

Use the same B checkpoint and B search labels for two single updates. B1 retains the KL coefficient of 1. B03 uses 0.3, the strongest reduced coefficient from It-13 by point estimate. Both use the same swap-aware policy, four epochs, hard labels and the same 80 export checks. Neither continues the earlier F or H checkpoint. This screen cannot test long-run recovery.

Evaluate both students with B and It-12 on S12DEV0 through S12DEV2999 with no search, using paired bootstrap intervals without multiplicity correction. Reusing the development panel and a single training seed limits generalization. Stop after this screen unless there is convincing evidence of an improvement over It-12. Do not resume the original schedule automatically.

Run from the repository root with the [online search data](../it14_online/plan.md) present.

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sts2_rl.optim.it14_screen
```
