# F4 collection throughput on the RTX 4090

## Where a training round spends its time

F4 round 96 took 150.45 s for 512 games. Collection took 104.80 s (69.7%). The remaining 45.65 s included training-batch preparation, PPO and checkpoint work. Device-wide one-second samples from `nvidia-smi` covered the last 38 seconds of collection (14.3% utilization, 116 W) and 44 seconds in the update window (78.5%, 345 W). Weighting these sample means by phase duration estimates 34% utilization for the round. The collection sample misses its beginning and includes the tail when fewer environments remain active. GPU utilization measures time with active kernels, not achieved FLOPS.

## Frozen collection test

The benchmark uses F4 round 95 weights and the round 96 block of 512 training seeds (S6TRB66560 through S6TRB67071). It restores the mixed objective allocation from the first 95 rounds. A four-game warm-up precedes the sweep. Torch sampling resets to seed 42 for each setting. Different batch shapes assign random draws to different games, so compare decisions per second alongside elapsed time. One pass per setting gives a preliminary comparison. No optimizer, evaluation split, checkpoint write or training counter is involved.

Run from the repository root after building the release bridge. The benchmark prints one JSON line per setting. Run the second command in another terminal during collection to record device utilization. For each collection interval, average samples from one second after the reported local start until the end, excluding the first partial sampling window.

```bash
env PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sts2_rl.terminal_10m.benchmark_collection --round 96 --workers 32 64 128
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 1
```

The bridge timer covers the entire synchronous request including Rust simulation, serialization, pipes and Python JSON decoding. The encoder timer covers Python observation construction for combat and macro decisions. The remainder includes trajectory bookkeeping, tensor collation, policy inference, sampling and synchronization. These are elapsed wall times. GPU work can overlap CPU work, so utilization cannot be added to the timer shares.

## F5 on the same RTX 4090, rounds 881–910

The running configuration used 12 rollout processes with 22 engines each, 512 games per round, BF16, TF32 enabled, fused AdamW, one PPO epoch and minibatches of 128. The active pool had 264 engine slots. The saved `workers=32` field applies to the fallback collector. These timings cover a later policy and longer trajectories than the F4 test above.

| Measurement | Result |
| --- | ---: |
| Mean round timer | 61.25 s |
| Collection | 32.62 s (53.3%) |
| Remaining work including GAE, PPO and checkpoint | 28.62 s (46.7%) |
| Wall time between starts of rounds 881 and 911, divided by 30 | 61.37 s |
| Full runs per hour at that wall rate | ~30,000 |
| Mean decisions collected per round | 212,688 |
| Mean optimizer steps taken / planned | 977.5 / 1,662.1 |
| Rounds ending early at the KL guard | 23 / 30 |
| Mean round time with / without early stop | 55.55 / 79.97 s |

The local sources are the training array in `target/terminal_10m_f5/curve.json` and timestamps in `run.log`. The fraction of collected transitions consumed by PPO was 58.82%, calculated as the sum of optimized transitions divided by total transitions. All trajectories still contribute to rollout statistics and batch preparation. Changing the KL target or the minibatch size can change learning dynamics. A short round alone is weak evidence of an engineering speedup.

During round 911, device-wide one-second samples averaged 33.0% GPU utilization in collection (33 samples) and 68.0% in the update phase (23 samples). The observation window excluded the first 1.5 seconds after each status change. Device memory in use averaged about 8,550 MiB. These samples identify a phase worth profiling, without assigning the idle time to a specific operation.

### First experiments

1. Freeze F5 weights, seed block and precision. Time worker wait, observation transfer, padding, inference and action return separately. The current collector waits for all active workers on each decision wave. Test packed observations and reusable buffers before changing scheduling. Compare 12 × 22 against nearby worker configurations at similar total concurrency.
2. Replay the same saved batch with identical minibatch order and optimizer state. The current collator constructs eight feature groups with separate masks and IDs. Test pinned staging buffers, fewer host-to-device copies and prefetch of the next minibatch. Compare outputs, losses, gradients, KL and stop step. Keep the safety checks.
3. Compare collection decisions per second, update time per minibatch and total wall time across multiple rounds. If scheduling changes which games get which random draws, evaluate sampled policies on matched seeds and compare victories per training hour.

A sensitivity calculation using the recorded timers gives 53.09 seconds per round if collection time falls by 25% with all other costs fixed. Reducing time in both phases by 20% would give 49.00 seconds. Both estimates require a benchmark to validate.
