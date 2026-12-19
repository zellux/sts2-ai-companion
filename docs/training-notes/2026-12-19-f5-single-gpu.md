# What fits on one GPU?

On one RTX 4090, F5 completed 40,960 training games between R800 and R880 in 86 minutes and 26 seconds. See the [timing diary](../tutorial-rl-from-scratch.md) and [collection profile](../../experiments/terminal_10m/collection_throughput.md).

Separately, the [frozen R1757 policy](../../experiments/terminal_10m/f5_r1757_ascension.md) won 42 of 128 A0 runs. The timing interval measures throughput, not time to reach that policy. Do not substitute the rolling training rate for this evaluation.
