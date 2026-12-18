# A tenfold target for single-GPU end-to-end training

## Define the result before changing the trainer

Use the [F5 R881–910 measurements](collection_throughput.md) on one RTX 4090. They average 512 games in 61.37 seconds of wall time, 212,688 decisions collected and about 125,100 optimized transitions. The two success criteria answer different questions.

| Criterion | Baseline | Tenfold target |
| --- | ---: | ---: |
| Equivalent late-stage rollout and update work | ~30,000 games/hour | ~300,000 games/hour, 6.14 seconds per round |
| Time to a predeclared held-out victory rate | Measure from a common initialization | At most one tenth of baseline time |

Compare games of similar length and report decisions per second alongside games per hour. Shorter games due to early deaths, skipped PPO work or a changed KL threshold could all raise throughput. For the fixed-work test, replay the same minibatches and optimizer step count. For learning efficiency, run an independent old-policy control with the same evaluation schedule and hardware. Count data generation, teacher inference, distillation, updates and evaluation. Report any reused checkpoint and its original training cost separately.

A serial 6.14-second budget could allocate 3.0 seconds to collection, 2.8 to updates and 0.34 to everything else. That means about 70,900 decisions/s and 44,700 optimized transitions/s. These are targets. Collection and training share a GPU, so overlapping both does not remove their combined compute demand. At the current 32.62 seconds of collection and 28.62 seconds of remaining work, even perfect overlap without any other speedup would give at most about 1.88×.

## Replace the execution path while retaining the F5 learning rule

1. **Keep game state inside Rust.** Run independent games in a native worker pool. Emit typed buffers for visible features, legal action IDs, offsets, terminal flags and milestone hits. Retain a slow reference bridge for replay. The existing Rust combat feature encoder covers part of the work. F5 also needs macro state, variable-length legal actions and target positions. Compare both paths on identical saved actions, including forced choices, shop prompts, boss changes and truncation. Reject any feature or legality mismatch.
2. **Share packed observations.** Allocate bounded host buffers with explicit ownership and backpressure. Each request carries game ID, decision index, policy version and row offsets. Gather ready games without waiting for every worker. A GPU batch returns actions to Rust while keeping log probabilities, five values and offsets for learning. Use a per-game random stream to keep scheduling independent of the random draws. Validate that a slow or restarted worker cannot duplicate a transition.
3. **Keep one policy version per collection.** Freeze weights for the 512 games. Overlap CPU stepping and GPU inference within that version. Refill finished slots and measure the drain at the end. Finish trajectories before computing milestone masks and per-head GAE. Use a compact trajectory store and bounded pinned staging. Measure memory first. If the round exceeds VRAM, stream chunks. Preserve complete episodes, clipping, KL checks and the original minibatch membership.
4. **Make variable-length execution efficient.** Project only real tokens, pack each example into a contiguous sequence and preserve the run token and all legal action indices. Start with length buckets inside each minibatch and one reduction over the original batch. Test a variable-length attention path against it. Avoid cross-game attention. Benchmark fixed shapes and CUDA graphs after measuring launch overhead. The linked reference benchmark isolates the layout change.
5. **Test a smaller network only if needed.** If measured GPU forward plus backward alone exceeds the round budget, test a shared 4-layer, width-192 student against the current 8-layer, width-320 network. The dense block arithmetic scales to about 18% at equal token count. This is a compute ratio. Actual speed and playing strength must be measured. Use current F5 soft policy targets plus milestone outcomes to initialize the student, then continue on-policy PPO. Keep the same visible inputs, legal actions and rewards. Include an equally sized PPO-only control. Do not charge the teacher cost to a different experiment and call the result a from-scratch speedup.

## Validate the time-to-strength claim

For a continuation experiment, start from a common earlier checkpoint and specify a target such as 20% A0 victories before launching. Verify the starting checkpoint is below target on a separate pilot panel. Use sampling at temperature one with no search, common evaluation maps and a fixed schedule. Use at least two consecutive qualifying evaluations, then confirm on an untouched panel. Compare multiple independent training seeds, report the distribution of elapsed times and flag runs that never qualify. Track Act 3 conversion, earlier survival, decision counts and truncation. Keep a separate random-initialization experiment for the full training claim.

A system that processes four times as many comparable games per hour and needs 40% as many games could meet the tenfold time target. Neither multiplier has been demonstrated. If any advantage depends on stale policies, test explicit off-policy correction in a separate experiment. Do not silently reuse stale trajectories as ordinary on-policy PPO.

## Layout prototype on frozen F5 R900

The [benchmark](../../python/sts2_rl/terminal_10m/benchmark_layout.py) uses 24 CPU-sampled games on F5PERFBUDGET0–23 with eight environments, FP32 and Torch seed 900. The 10,191 decisions include 1,951 single-action states and zero truncations. Those states still supply value targets and advance the discount clock. Dropping them would change F5. A separate CPU microbenchmark using the same seeds measured about 9.5 kB per observation with protocol-4 pickle in groups of 22. At 70,900 decisions/s that would move about 674 MB/s before extra copies. This is an estimate of payload demand.

Each minibatch keeps its 128 sampled decisions (including a short final batch). The prototype removes group-specific padding after input projections, sorts within that batch by total length, and applies the blocks to groups of at most 32. It restores the original row and action order.

| Quantity across the sampled observations | Original | Prototype |
| --- | ---: | ---: |
| Valid tokens | 214,475 | 214,475 |
| Token positions presented to the blocks | 937,702 | 343,623 |
| Sequence length squared summed over examples | 124,970,012 | 24,830,239 |

The layout reduces padded positions by 63.4% and the dense attention pair count by 80.1%. These are shape counts for shuffled update batches. The rollout batch distribution can differ. The theoretical minimum for block positions on this sample is 214,475, a 4.37× reduction. Projection, optimizer and simulator costs remain.

The first five shuffled batches and the batch containing the longest example took 23.77 s in the original CPU forward pass and 7.16 s with the prototype, including dispatch and excluding input collation. The largest absolute differences were 1.08e-6 in action probabilities and 2.93e-6 in value logits (rounded up). This is one CPU timing pass with a deliberately long example. The small synthetic unit test also checks gradients. The production trainer does not import the prototype.

Reproduce from the repository root with the local checkpoint and release simulator.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest sts2_rl.terminal_10m.test_benchmark_layout
.venv/bin/python -m sts2_rl.terminal_10m.benchmark_layout target/terminal_10m_f5/tier-900.pt
.venv/bin/python -m sts2_rl.terminal_10m.benchmark_layout target/terminal_10m_f5/tier-900.pt --games 8 --gpu-probe
```

### RTX 4090 feasibility check

The CUDA probe uses the first eight of those seed names and generates 3,352 decisions on the CPU. The input batches are already on the GPU. Each timing covers one BF16 forward pass with synchronization. The original F5 training job was active, so these are directional measurements with contention. The results exclude sampling, backpropagation, optimizer work and the simulator.

In an initial two-way test, splitting into four microbatches took 20.29 ms versus 7.94 ms for the original median. This contradicts a prediction based on CPU timing alone. The split implementation has extra GPU dispatches and synchronization from dynamic indices. A second experiment keeps the whole minibatch together and gathers valid positions using an index plan, testing both precomputation and including plan construction.

| Second probe, 18 timed calls per layout | Median forward ms | Max absolute action probability difference | Max absolute value logit difference |
| --- | ---: | ---: | ---: |
| Current padded batch | 7.28 | 0 | 0 |
| Compact subgroups of 32 | 20.18 | 0.01300 | 0.0625 |
| Whole batch, prepared indices | 5.90 | 0.00864 | 0.0625 |
| Whole batch, including index construction | 9.28 | 0.00864 | 0.0625 |

**Decision.** Keep the current trainer. Test a native producer that emits compact offsets as it writes observations, avoiding GPU-side index discovery. Prepared indices achieved 1.23× in this forward-only probe. The end-to-end gain remains unknown. BF16 outputs differ, so also check sampled outcomes, KL and optimizer trajectories before adoption. The serial update budget of 2.8 s divided by 978 optimizer steps is 2.86 ms per step, including backward and optimizer. Even the best median forward latency here exceeds that budget on a shared GPU. Repeat on an idle card and test a lower-cost student before committing to a full native rewrite.

## First production change · Keep the layout and reduce collation overhead

The [collator](../../python/sts2_rl/terminal_10m/observation.py) retains the original group widths, padding, masks, dtypes and ordering. Equal-length groups stack directly, ragged groups build the validity mask by broadcasting, and fresh host arrays transfer with nonblocking copies on the consuming stream. The trainer still uses the original Transformer, five heads, full minibatches, PPO and KL guard. The experimental compact layouts remain isolated.

The [paired benchmark](../../python/sts2_rl/terminal_10m/benchmark_batch.py) restores R900 model weights, optimizer state and CPU/CUDA random states before each measurement. It uses the same F5BATCH seed block within a size, BF16, minibatches of 128, one epoch and the same initial milestone weights for both implementations. The order is original, new, new, original after a two-game warmup. Times below are means of the two measurements per implementation. The update column includes batch preparation. Training checkpoint I/O and dashboard publishing are excluded.

| Games | Workers × engines | Collator | Collection (s) | Preparation and update (s) | Total (s) | Relative throughput |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 32 | 4 × 8 | Original | 8.73 | 3.43 | 12.16 | 1.00× |
| 32 | 4 × 8 | New | 6.47 | 3.59 | 10.06 | 1.21× |
| 128 | 6 × 22 | Original | 13.78 | 16.89 | 30.67 | 1.00× |
| 128 | 6 × 22 | New | 10.62 | 15.96 | 26.58 | 1.15× |

The 32-game runs each collected 13,339 decisions and performed 105 optimizer steps. The 128-game runs each collected 54,079 decisions and performed 423 steps. Episode summaries, milestone progress, actions, old log probabilities, old values, training metrics and resulting model tensors matched exactly within each size. The main gain was in collection. Updates alone were slower in the smaller test. Both tests shared the RTX 4090 with active training, and neither measured the normal 512-game round. Do not extrapolate a production speedup from these timings.

The next trainer launch loads this change automatically. Existing processes retain their imported code. New round logs record host wall time for preparation including summaries and publishing the update status (`prepare_s`), the optimizer routine (`update_s`), and checkpoint serialization and replacement (`checkpoint_s`). These fields supplement `collection_s` and `seconds`. There are no added device synchronization calls in the trainer. Review comparable rounds by decision count and optimizer steps.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export STS2_TERMINAL_TEST_DEVICE=cuda
.venv/bin/python -m unittest sts2_rl.terminal_10m.test_batch
.venv/bin/python -m sts2_rl.terminal_10m.benchmark_batch target/terminal_10m_f5/tier-900.pt
.venv/bin/python -m sts2_rl.terminal_10m.benchmark_batch target/terminal_10m_f5/tier-900.pt --games 128 --procs 6 --engines 22
```

## Production follow-up through R1000

F5 switched at the R935 checkpoint. Each window covers 65 rounds of 512 games (33,280 starts). The round timer excludes the pause between versions. The decision rate divides total transitions by total collection time.

| Metric | R871–935 | R936–1000 |
| --- | ---: | ---: |
| Mean seconds per round | 60.63 | 57.15 |
| Mean collection seconds | 33.14 | 31.56 |
| Decisions per collection second | 6,380 | 6,726 |
| Mean optimizer steps | 915.52 | 897.12 |
| Full updates without KL early stop | 16 | 14 |
| Mean round seconds on full updates | 80.91 | 77.04 |
| Online wins | 22.44% | 23.68% |
| Mean floors cleared | 41.42 | 41.73 |

Observed throughput rose 6.1% and collection throughput rose 5.4%. Optimizer work varied and the old window included concurrent benchmarking. These are sequential observations with changing policies. They cannot isolate a causal speed or strength gain. R951–1000 averaged 24.19% wins. At R1005, the last 20 rounds averaged 23.38%. The two capped runs in the new window reached 2,500 steps in card selection, S6TRB576539 in R960 and S6TRB590959 in R988. The terminal phase alone cannot establish a loop.

## Further options with identical inputs and sampling

R958–1007 averaged 54.84 s per round, including 31.75 s collecting 213,506 decisions, 21.35 s in the optimizer routine, 0.59 s preparing data and 0.15 s saving the checkpoint. With the current KL guard, the optimizer used 102,801 transitions on average. Prioritize the collection path. Preparing and saving together account for about 1.4% of round time.

An exploratory BF16 inference probe used the eight R900 CPU games from the layout experiment. Shuffle observations with Python seed 42, pre-collate up to 24 full batches per size on the GPU, and reset Torch seed 111 before each pass. Compare the usual per-forward autocast scope with a scope spanning repeated forwards on frozen weights, disabling autocast during sampling. A separate variant combines action IDs, log probabilities and values into one FP32 transfer. The original three-copy variant also builds the same row lists for comparison. Timings below are median milliseconds per batch across four passes per configuration in each run, with the test order changed between runs. The active training job shared the GPU.

| Batch | Current | Longer autocast scope | Combined return | Both |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 7.14 / 6.84 | 6.84 / 6.59 | 8.86 / 7.27 | 7.43 / 6.73 |
| 128 | 9.11 / 9.74 | 9.54 / 10.83 | 7.82 / 9.47 | 8.23 / 9.75 |
| 264 | 28.37 / 24.78 | 26.97 / 22.60 | 28.20 / 23.89 | 25.24 / 26.26 |

Sampled actions, selected action log probabilities, all five sigmoid values and final CUDA RNG states matched exactly within each size. These timings exclude collation, worker communication and updates. The cache scope helped the 264-row case but hurt at 128. Any such scope must end before parameters change. No variant is enabled in training.

The same observations serialized in groups of 22 with ForkingPickler used about 9,504 bytes per decision under protocol 4 and 9,423 under protocol 5. At the observed collection volume the former represents roughly 2.03 GB of payload per round before pipe overhead. Protocol 5 alone cut payload by less than 1% and increased unpacking time in both passes. The next candidate is a packed numeric worker response with explicit lengths and offsets, retaining the same per-worker slots, row order, completion barrier and sampling calls. Separately test one-batch lookahead on the existing PPO permutation, discarding unused prefetched batches on KL stop. Require the same optimizer state, action traces, RNG state and final weights before rollout.

## Packed worker observations and PPO lookahead

Each worker packs six or more active rows by token group. A lengths vector indexes the concatenated feature matrix and ID arrays. The parent reconstructs ordered NumPy views. Smaller batches retain the original list format. This reduces the number of objects serialized through the existing pipe. Seed allocation, synchronization, sampling, tensor dtypes and PPO remain unchanged. Parallel multi-head training uses packing by default on the next start. Pass `--no-packed-rollouts` to revert without migrating a checkpoint. Single-head training and standalone evaluation retain their defaults.

A communication probe replayed real R900 observations through 12 worker pipes with 22 rows each for 40 exchanges (10,560 rows per pass, drawn repeatedly from a smaller set). Median elapsed time across three passes fell from 366 to 183 ms. This isolates packing, transport and reconstruction. It excludes simulation, inference and optimization.

An exploratory eight-run comparison crossed packing with threaded PPO prefetch on 88 games per run. Mean collection fell from 9.744 to 9.126 s with packing. Mean batch preparation plus PPO rose from 10.040 to 10.269 s with prefetch. A second prototype prepared one batch on the main thread after queuing backward kernels. On a fixed 8,751-decision batch (69 updates, six measured passes per mode after warmup), median PPO time rose from 2.240 to 2.356 s. Both prototypes passed exact numerical checks. Neither prefetch implementation shipped.

### Reproduce the final comparison

Run on an RTX 4090 with the F5 R900 checkpoint. The benchmark warms up, then runs original, packed, packed and original, restoring the checkpoint and Torch RNG before each pass.

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  -m sts2_rl.terminal_10m.benchmark_batch target/terminal_10m_f5/tier-900.pt \
  --games 88 --procs 4 --engines 22 --pipeline
```

| Worker format | Collection (s) | Batch preparation and PPO (s) | Combined (s) |
| --- | ---: | ---: | ---: |
| Original | 8.762 | 11.260 | 20.022 |
| Packed | 8.294 | 10.371 | 18.665 |
| Packed | 9.580 | 10.933 | 20.513 |
| Original | 9.936 | 13.585 | 23.521 |

Mean collection time fell from 9.349 to 8.937 s (4.4%). Training shared the GPU and the unchanged PPO phase varied substantially. The combined timing excludes checkpoint I/O. Applying 4.4% to R1032's 36.92 s collection time would save about 1.6 s of 80.65 s. This projection needs verification at 512 games and 12 workers.

All four passes matched on episode summaries, milestones, 36,210 actions, old log probabilities and values, returns, advantages, masks, metrics, optimizer state after 283 steps, model weights and Torch CPU/CUDA RNG states at zero tolerance. CPU tests also compare observation arrays, rewards and truncation bootstraps, including worker refills. The wire tests cover both standard and P0 inputs. A temporary CUDA run resumed a six-game multi-head checkpoint from the original transport with packing enabled. The single-head smoke test and all 66 terminal training tests passed.

## GPU duty cycle and host copies

On December 17, 2026 the live RTX 4090 reported PCIe Gen4 x16. The running trainer still used the original worker messages. Match one-second `nvidia-smi dmon -s put` samples to local training log timestamps, excluding transition seconds. Sampling has gaps. SM utilization measures activity over time and cannot measure useful FLOPs or identify individual stalls.

| Round and phase | Local time | Samples | Mean SM busy | Mean power | Mean PCIe RX / TX (MB/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| R1035 PPO | 21:29:08–13 | 6 | 71.2% | 278 W | 438 / 67 |
| R1036 collection | 21:29:15–44 | 28 | 29.9% | 190 W | 305 / 75 |
| R1037 PPO | 21:30:22–33 | 11 | 68.3% | 269 W | 360 / 18 |

R1017–1036 averaged 30.94 s collecting and 20.93 s updating per 53.67 s round. KL stopped 15 of 20 updates early. R1036 used 96 steps in 2.39 s. The phase mix alone can depress average GPU activity. Concurrent experiments perturbed some rounds. The short samples give little evidence of sustained PCIe saturation, but can miss short bursts. The rollout loop waits for sampled actions on the host and then for all active workers before the next inference. These dependencies can leave gaps even on a fast bus.

### Replay probes

Shuffle 3,352 cached R900 observations with Python seed 42. Across 32 measured windows per size after four warmups, starting at (iteration × batch size) modulo (row count − batch size), median padded sizes were 3.49 MB for 128 and 7.45 MB for 264. Median CPU collation took 1.73 and 4.20 ms. Independently timed copies of 21 nonempty tensors to newly allocated device tensors including synchronization took 1.50 and 5.94 ms. Actual CUDA collation took 2.88 and 8.27 ms. These independent medians are not additive. The GPU was shared.

For the first window of each size, rotate four copy modes with preallocated destinations, synchronize around each measurement and take medians over 40 trials per mode after four warmups. Times in ms.

| Rows | MB | Pageable | Already pinned | Stage into pinned then copy | Single pinned buffer of equal size |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3.63 | 0.619 | 0.251 | 0.499 | 0.181 |
| 264 | 46.72 | 6.550 | 2.004 | 6.482 | 1.938 |

The second window is an outlier. One row required 182 action slots. Only 1,560 of 48,048 slots were valid. The action group occupied 44.64 MB. The shuffled sample does not establish production frequency. The single buffer test excludes packing. Staging an extra host copy erased most of the benefit.

Next measure live batch size, valid and padded action counts, worker wait, host collation and GPU event timings on an isolated replay. Test writing directly into reusable pinned buffers with completion events before reuse, or transferring valid actions and restoring identical padding on device. Preserve the same shapes, masks, action order, sampling calls and PPO permutation. Check exact parity and whole-round throughput before deployment.

## One-batch PPO pipeline with a separate CUDA transfer stream

The PPO permutation is available before the first minibatch of each epoch. A temporary prototype used a single background worker to prepare batch N+1 while the training thread processed batch N. In the two-stream variant the worker also queued nonblocking host-to-device copies on a separate CUDA stream. The compute stream waited on a per-batch completion event and recorded its use of the tensors so the allocator could not reuse them prematurely. Only input preparation moved ahead. Model evaluation and updates stayed in order.

Each experiment used 22 R900 games (8,751 decisions, 69 optimizer steps), one BF16 epoch with batch size 128 on the shared RTX 4090. Restore the checkpoint and Torch RNG for each replay. After one baseline warmup, run ABC, CBA, BCA, ACB with A as the original update, B as background CPU preparation with main-stream copies and C as background preparation with independent-stream copies. Compare elapsed time including CPU preparation and final synchronization. The two experiments used separate baselines because concurrent training load varies.

| Host preparation | Original (s) | Main-stream copies (s) | Separate stream (s) |
| --- | ---: | ---: | ---: |
| Copy assembled tensors into pinned memory | 2.706 | 2.628 | 2.742 |
| Assemble directly in pinned tensors through NumPy views | 2.377 | 2.346 | 2.296 |

The table reports medians of four timed passes per cell. All replays matched the corresponding reference metrics, optimizer state tensors, weights and CPU/CUDA Torch RNG at zero tolerance. Direct assembly with a separate stream reduced median update time by 3.4% against its original baseline and 2.1% against main-stream copies. Its individual timings ranged from 2.028 to 2.462 s. Shared GPU load and few repetitions limit confidence. The experiment measured elapsed time, without a kernel timeline to quantify actual overlap. With the R1017–1036 update fraction, 3.4% would translate to roughly 1.3% per round if sustained. No trainer change was enabled.

During rollout the next observation of a given game depends on the action returned from inference. An independent opportunity is to prepare and copy ready worker slices while other workers finish the same step, preserving the full inference batch and row order. The final padded shape may depend on the last worker. Measure this wait and the cost of assembling slices before adopting it. Overlapping subsequent on-policy collection with the current PPO update would introduce stale weights.
