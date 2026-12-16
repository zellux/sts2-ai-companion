# Adaptive full-run PPO learning curve

The experiment starts at the sampled PPO1 checkpoint with its AdamW state. It trains the shared 10,350,914-parameter Ironclad A0 policy on complete runs, using only final Victory as reward with gamma 1. No new imitation phase or Boss restarts are included. We use 32 simulator workers, a learning rate of 0.000005 and one shuffled epoch of minibatches of up to 64 decisions per update.

## Schedule and interpretation

| Target runs per update | Fixed dev draws | Total dev draws | Policy RNG seeds |
| ---: | ---: | ---: | --- |
| 256 | 180 | 180 | 1–3 |
| 512 | 180 | 360 | 1–6 |
| 1,024 | 180 | 540 | 1–9 |

Measure the starting policy and rounds 1, 2 and 4. Evaluate every four rounds thereafter, shortening the gap to two after a batch increase or a change of at least five fixed-panel wins. Also evaluate at each pass boundary. A short final batch closes a pass without mixing maps across passes.

For the four most recent checkpoints at a common target size, compare the last two fixed-panel win counts combined with the preceding two combined. A gain of at most one win in 360 attempts triggers the next size. This rule also responds to declines. It is a scheduling heuristic. Larger batches change the number of optimizer steps per frozen policy and may introduce more policy drift. The curve measures this adaptive training procedure. A controlled estimate of the effect of run count alone would require a fixed schedule and replicated training seeds.

The core panel always plays the same 60 Stage 6 dev seeds three times. Extended panels include those draws. The chart resamples paired maps 10,000 times to estimate uncertainty for changes from one checkpoint to the next. Extra policy draws still share maps. Repeated dev checks and adaptation limit conclusions about generalization. The milestone holdout stays sealed.

## Local operation

Run from this worktree with the release bridge and local PPO1 checkpoint. The runner holds a single-writer lock. Restarting the same command loads the most recent completed round, optimizer and RNG after an interruption. The original timed pilot saved the first round before switching to adaptive scheduling. The same command also runs the schedule from scratch in an empty output directory.

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.overnight --initial target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt --out target/terminal_10m_overnight
```

Open [the local dashboard](../../target/terminal_10m_overnight/index.html) from the worktree. The page reloads every minute while active. The same directory holds curve.csv, curve.json, raw episode summaries, tier checkpoints, two alternating recovery files and state.json. The chart updates at collection, optimization and evaluation boundaries. Weights and run files stay local. Creating a STOP file in the output directory requests a pause at the next boundary. Move that file aside before restarting. An interrupted evaluation can be rerun from the saved weights.

The first pass visits S6TR12256 through S6TR99999 once. Later passes permute the same training offsets with RNG seed 4096 plus the zero-based pass index. The model samples fresh actions. There is no morning deadline. The unattended budget is four passes, or 350,976 full training runs including the pilot. The runner also stops on an error or less than 4 GiB of available disk space. A host shutdown, WSL termination or reboot interrupts training. Use the adaptive runner to restore these checkpoints because its cursor counts cumulative games across permutations.

## Initial observations

PPO1 won 7/180 fixed dev attempts. After 256 and 512 additional runs the counts were 4/180 and 4/180. The first two updates took 78.3 and 73.3 seconds excluding evaluation. These values establish the starting points. The live dashboard contains later results.

## Entropy bonus ablation

Control A used an entropy coefficient of 0.01 and paused after 20 updates and 10,240 additional training runs. On the fixed dev panel, first-act clears fell from 147/180 at 4,096 games to 17/180 at 6,144 and 11/180 at 10,240. At the last checkpoint there were no Victories in 540 sampled dev attempts. On the earlier 8,192-game checkpoint, greedy play cleared Act 1 in 45/60 attempts while sampling cleared it in 43/360. The gap motivates an entropy ablation. These observations alone cannot identify the cause.

Arm B reloads the original PPO1 weights, optimizer and RNG. It removes the entropy term from the PPO objective while keeping masked sampling, entropy logging, the value loss, advantage normalization and terminal returns unchanged. The first 20 updates follow the frozen control schedule with four batches of 256, fourteen of 512 and two of 1,024. Both arms evaluate after rounds 0, 1, 2, 4, 6, 10, 14, 18 and 20. After that the adaptive schedule resumes, outside the matched comparison. The 180 initial dev episode summaries matched exactly.

Run with the frozen A output directory present. The comparison uses A's schedule and dev counts for display. Training receives only the predetermined batch sizes and evaluation cadence from A.

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.overnight --initial target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt --out target/terminal_10m_noentropy --no-entropy --control target/terminal_10m_overnight
```

Open the [local B dashboard](../../target/terminal_10m_noentropy/index.html) for both curves. The original [control dashboard](../../target/terminal_10m_overnight/index.html) remains frozen. Lower entropy alone does not establish better play. Compare Act 1 and full-run success at matched checkpoints, especially between rounds 10 and 14.
