# F8 arm C rollout profiling

[Timed runs](rollout_r040.json) · [Production timing reference](r050_timing.json) · [Profiler](../../python/sts2_rl/optim/it16_profile.py)

## Protocol

Use the guarded v3 five-head F8 R40 policy and the production packed worker pool on the RTX 4090. Each configuration starts a separate process, warms up on one game per worker and times 128 full games on PROFILEF8A0 through PROFILEF8A127 with BF16 inference and Torch seed 42. No optimizer steps enter the comparison. The same simulator seeds can generate different trajectories when batch shapes change. Compare decisions per second alongside batch duration. Startup, model loading, warmup and shutdown are outside the timers.

```sh
export PYTHONPATH=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for pair in 4:16 8:8 8:16 6:16 4:8 8:16 4:8 8:16 4:8
do
  .venv/bin/python -m sts2_rl.optim.it16_profile "${pair%:*}" "${pair#*:}"
done
```

Run on an idle device for a standalone comparison. These measurements shared the device with ongoing training. The profiler reads the last training log line every 16 inference batches. The split field includes intervals with matching endpoint labels and omits transitions and the final incomplete interval. Compare within the same background phase. The recorded order alone cannot reproduce that phase.

## Timer definitions

- Receive includes waiting for workers, deserialization and unpacking. Collation includes building the input batch and dispatching device transfers. Policy time runs from the end of collation through the first action send boundary, including inference, sampling and synchronization. Host timing cannot isolate GPU kernel execution.
- Worker totals are summed seconds across overlapping processes. Encoding includes the guard. Engine receive includes JSON decoding. Sending can include pipe backpressure. Do not add these times to parent wall time.
- Peak MiB measures the benchmark process's CUDA allocations. Minimum available MiB samples system RAM every 64 batches. It excludes short dips between readings.
- The 128-game comparison includes the shrinking tail as games finish. The first 200 batches give a second view with more active engines. Production runs 512 games per round, so extrapolation requires validation.

## Measurements

| Processes × engines each | Main trainer collecting (decisions/s) | Main trainer updating (decisions/s) | Mixed |
|---|---:|---:|---:|
| 4 × 8 | 2,497 and 2,349 | 1,737 | — |
| 4 × 16 | 3,143 | — | — |
| 8 × 8 | — | 2,756 | — |
| 6 × 16 | — | — | 3,166 |
| 8 × 16 | 4,819 and 4,053 | 3,511 | — |

All nine timed batches finished naturally. Worker guards checked 460,515 decisions with zero errors. The main comparison reverses order in the second pair. With the trainer collecting, pooled throughput rose from 2,421 to 4,403 decisions/s (+81.9%). Over just the first 200 batches it rose from 2,798 to 5,065 (+81.0%). Both repeats favor 8 × 16. The spread is material and two repeats cannot establish a precise speedup.

| Mean per test while the trainer collected | 4 × 8 | 8 × 16 |
|---|---:|---:|
| Total seconds | 21.35 | 11.54 |
| Receive seconds | 7.84 | 4.88 |
| Collation seconds | 2.50 | 2.18 |
| Policy and synchronization seconds | 10.68 | 4.08 |
| Inference batches | 1,836 | 521 |
| Mean decisions per inference batch | 28.1 | 97.5 |
| Peak CUDA allocation (MiB) | 258 | 538 |

Larger batches reduced the number of policy calls. Receive became the largest parent component at 42% of elapsed time. At 8 × 16 the lowest sampled available system memory was 2,120 MiB. Swap use increased during the experiment. Larger pools and simultaneous full 512-game buffers need a dedicated run.

An earlier timing attempt failed during aggregation. A separate disposable PPO update was terminated under VRAM pressure with 743 MiB free. Neither attempt enters these totals. Training continued, but concurrent profiling slowed the trainer, especially R55. The first 4 × 16 measurement began just as the disposable process was shutting down. These runs cannot quantify KL or backward-pass cost.
