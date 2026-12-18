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
