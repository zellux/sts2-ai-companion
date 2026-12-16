# Terminal PPO Progress and the A0 Victory Milestone

## Training distribution

The simulator starts Ironclad A0 in Overgrowth and plays a full three-act run. The bridge generates the map, rewards and encounters using each run seed. The run policy chooses the route and all combat and macro actions. No starting deck, boss, route, or late-act encounter was selected as a training scenario.

The 512-run behavior-cloning continuation started from the 256-run checkpoint and collected 183,913 decisions on `S6TR0–511`. There were six teacher Victories. Their decisions received four times the policy-loss weight. The value targets retained their original weight.

Three PPO updates used 64 complete runs each on `S6TR10000–10191`, collecting four, zero and one Victories respectively. A separate branch from the same BC checkpoint used a single update with 256 runs on `S6TR10000–10255`. It collected five Victories and reached Act 3 in 75 runs. The training configurations reuse some starting seeds and generate their own trajectories. Both used the student's sampled actions and the original Victory-only reward with `gamma=1`. The larger batch also used a different learning rate and minibatch size.

## Development and archived blind evaluation

| Checkpoint and action rule | Act 1 cleared | Act 2 cleared | Victory |
| --- | ---: | ---: | ---: |
| Weighted BC, greedy | 54/60 | 19/60 | 1/60 |
| Weighted BC, sampled | 51/60 | 16/60 | 2/60 |
| PPO update 1, sampled | 53/60 | 16/60 | 3/60 |
| PPO update 2, sampled | 54/60 | 20/60 | 2/60 |
| PPO update 3, sampled | 51/60 | 16/60 | 1/60 |
| Single 256-run PPO update, greedy | 54/60 | 19/60 | 1/60 |
| Single 256-run PPO update, sampled | 49/60 | 21/60 | 0/60 |

The sampled checkpoint after PPO update 1 had the most dev Victories. Its weights, action rule and policy RNG seed were frozen before one evaluation on the original 100 Stage 6 blind seeds. It cleared Act 1 in 88 runs and Act 2 in 36, with zero Victories. The archived teacher result on the same seeds was 88 Act 1 clears, 35 Act 2 clears and one Victory. These rare outcomes motivate an absolute target. [Measured results, configurations and per-seed records](a0_ppo_progress.json).

## First absolute line

The first milestone is **at least 20 three-act Victories in 100 runs** on the fresh [A0 holdout](../../contracts/terminal_10m_a0_milestone.json). It uses the same Ironclad A0 and Overgrowth start. Freeze checkpoint, action rule and sampling seed before opening the holdout. The holdout remains unevaluated after this pilot. The development results show an early baseline and finite PPO trials, with a substantial gap to the milestone.

## Act 3 replay audit

The Act 3 audit reloaded the checkpoint and sampling RNG used to collect the 256-run batch, then replayed `S6TR10000–10255` with 16 bridge workers. Each episode summary matched its original record. The audit counted the first Act 3 Boss entry from the visible combat room and the ending room from the last live observation. The replay kept the original weights fixed.

Of 75 runs entering Act 3, 55 reached a Boss and five won. The other runs ended at a Boss (50), normal enemy (12) or Elite (8). The five winning runs entered their first Act 3 Boss with averages of 2.6 potions and 25.8 cards. The corresponding averages for the 50 Boss losses were 1.74 potions and 30.34 cards. The groups reflect outcomes from the same policy and differ in other features as well. [Replay counts, entry measurements and checkpoint hash](a0_act3_replay.json).

## Reproduction

Use the 256-run BC initialization from the [previous experiment](summary.md#behavior-cloning-dev-baseline).

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python
trial=target/terminal_10m_teacher_challenge
.venv/bin/python -m sts2_rl.terminal_10m.train --device cuda \
  --out-dir "$trial/bc512w4" --init-checkpoint target/terminal_10m_bc256/bc/checkpoint.pt \
  --teacher-episodes 512 --bc-epochs 2 --bc-victory-weight 4 --ppo-updates 0

warm="$trial/bc512w4/checkpoint.pt"
for round in 1 2 3; do
  run="$trial/ppo$round"
  .venv/bin/python -m sts2_rl.terminal_10m.train --device cuda --out-dir "$run" \
    --resume "$warm" --ppo-updates 1 --episodes-per-update 64 --rollout-workers 16 \
    --ppo-learning-rate 0.00002 --ppo-epochs 1
  .venv/bin/python -m sts2_rl.terminal_10m.evaluate \
    --checkpoint "$run/checkpoint.pt" --workers 16 --out "$run/dev.json"
  .venv/bin/python -m sts2_rl.terminal_10m.evaluate --sample \
    --checkpoint "$run/checkpoint.pt" --workers 16 --out "$run/sample_dev.json"
  warm="$run/checkpoint.pt"
done

.venv/bin/python -m sts2_rl.terminal_10m.train --device cuda --out-dir "$trial/ppo256" \
  --resume "$trial/bc512w4/checkpoint.pt" --ppo-updates 1 --episodes-per-update 256 \
  --rollout-workers 16 --ppo-learning-rate 0.00001 --ppo-epochs 1 --batch-size 128
.venv/bin/python -m sts2_rl.terminal_10m.evaluate --sample \
  --checkpoint "$trial/ppo256/checkpoint.pt" --workers 16 --out "$trial/ppo256/sample_dev.json"
```

The evaluation switches `--split test` for the archived Stage 6 blind comparison and `--split milestone` for the fresh A0 threshold.

## Matched Act 3 Boss continuations

Replay the original training cohort with the weighted BC checkpoint. Keep the original step budget and check the full entry observation after replaying each action prefix. Use frozen PPO1 weights for every continuation. Reproduction requires the local checkpoints and rollout report from the previous runs.

```bash
base=target/terminal_10m_teacher_challenge
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.evaluate_boss \
  --source-report "$base/ppo256/report.json" --collection-checkpoint "$base/bc512w4/checkpoint.pt" \
  --checkpoint "$base/ppo1/checkpoint.pt" --out target/terminal_10m_boss_check/report.json \
  --workers 16 --sample-repeats 8 --seed 2027
```

All 256 episode summaries and 495 entry checks matched. No continuation was truncated. Greedy won 2/55 and sampling won 20/440. Resampling 55 paired starts with replacement 10,000 times gave a 95% percentile interval of −2.0 to +4.1 percentage points for the per-attempt difference. Only six starts yielded any sampled win, including both greedy wins. The other 49 starts may still admit winning lines. [Compact results by Boss and winning RNG seeds by start](a0_act3_matched.json).
