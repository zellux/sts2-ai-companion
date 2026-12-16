# Arm D · Full games and repeated continuations

## Decision at the end of C

The user requested a final check before switching experiments. C paused after round 41 (31,744 additional full games). This was an extra evaluation outside the periodic schedule. The checkpoint is `target/terminal_10m_kl/rolling-1.pt`, SHA-256 `acb4808dd62657868ba891667205801e97c728d44408a7d0734a2bb2677fe178`. See `extra-041.json`, `dev-041-{1..9}.json` and the [frozen C dashboard](../../target/terminal_10m_kl/index.html). The extra point is included in the dashboard and stored separately from the resumable schedule.

| C round | Full games | Act 1 | Act 2 | Three acts | Expanded three acts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 22,528 | 160/180 | 60/180 | 2/180 | 8/540 |
| 36 | 26,624 | 151/180 | 50/180 | 3/180 | 6/540 |
| 40 | 30,720 | 153/180 | 49/180 | 0/180 | 4/540 |
| 41 | 31,744 | 155/180 | 54/180 | 2/180 | 7/540 |

Round 41 gained 0.56 percentage points over round 40 on the expanded panel. A paired bootstrap across 60 maps with all nine draws per map gave a 95% interval of −0.37 to +1.67 points (10,000 resamples, NumPy seed 42). This small rebound falls within recent variation. Early acts remained much stronger than B at the same stages. We do not infer catastrophic forgetting from these numbers alone.

## Sampling design

D starts from the same PPO1 model, optimizer and random state as C. The 7E and 7F teachers only contributed to the prior warm start. The joint Transformer still receives visible observations and masked legal actions. Only final Victory yields 1. All other rewards are zero, with gamma 1. Live step caps bootstrap from the critic. Unsupported truncations are excluded. The entropy bonus stays disabled and the mean policy KL stopping threshold stays at 0.01.

1. Sample 256 complete games per round from consecutive training offsets starting at 12,256. Keep one uniformly sampled decision with multiple legal actions after the initial move per eligible game using reservoir sampling. Selection ignores wins, floors, cards and enemies.
2. Choose 32 distinct starts uniformly without replacement. Round 1 uses fresh starts. Later rounds use 16 fresh and 16 from the archive of all earlier eligible games. Branches never feed the archive.
3. Replay each prefix four times and verify the returned state against its SHA-256 fingerprint. The original 2,500-step limit includes the prefix. The simulator repeats the same seed, so different policy draws can still produce identical continuations.
4. Sample new suffixes using the current model before any update. PPO receives fresh full trajectories and new suffixes. Historical actions, probabilities and returns never enter the suffix loss. Every eligible new decision enters the same training pool, with no extra reward or hand-tuned behavior weights. Longer trajectories contribute more decisions. The mixed starting distribution changes the optimization objective and adds simulation cost.
5. Measure progress only from full starts on the 60 development maps. The first three policy draws per map form the fixed panel. Every fourth round, including baseline, uses nine draws in total. The blind panel stays sealed. Compare full-game counts, policy decisions, replay work, elapsed time and actual optimizer steps before interpreting differences from C.

## Reproduction and local artifacts

Run from the worktree root on CUDA. The first command stops after the two-round smoke test. The second continues to a total of 16 rounds using the saved state.

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_branches --initial target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt --out target/terminal_10m_branches --rounds 2
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_branches --initial target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt --out target/terminal_10m_branches --rounds 16
```

The [D dashboard](../../target/terminal_10m_branches/index.html#loss) uses full games on its horizontal axis. The output directory contains `state.json` with checkpoint and archive references, `tier-NNN.pt` with model, optimizer and sampling state, `entries-NNN.json` with training offsets, prefixes and fingerprints, `runs-NNN.json` with separate full and suffix summaries, and `dev-NNN-K.json` for evaluation draw K. The order of suffixes cycles through the ordered starts once per draw. A mixed group contains both a terminal win and a terminal loss. This counts opportunities to compare outcomes without changing the PPO advantage calculation. Use `curve.json` for full metrics including replay steps and `curve.csv` for evaluation points. Local watcher and process logs are `watch.jsonl` and `run.log`. These files stay outside Git.

## CUDA smoke test

The first 256 full-game summaries matched C exactly. Across two rounds, all 256 prefix restorations succeeded, including 64 draws from historical starts. The combined PPO batches contained 231,243 new decisions and excluded 42,872 replay steps. There were no truncations. The Transformer weights changed in both updates. Round 3 resumed from `tier-002.pt` and the two verified archives.

| Round | Full wins | Suffix wins | Mixed groups | Steps taken / planned | New decisions/s | Peak allocated MiB | Fixed dev wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | — | — | — | — | — | — | 7/180 |
| 1 | 1/256 | 4/128 | 0/32 | 1,056/1,824 | 1,796 | 2,877 | 2/180 |
| 2 | 2/256 | 4/128 | 0/32 | 1,790/1,790 | 1,781 | 2,918 | 5/180 |

Each round had one start with four winning suffixes. The eight winning suffixes came from only two starts. Suffix lengths varied even among wins, but none of the 64 groups showed both outcomes. This limits the evidence for within-state credit assignment. The planned 16-round pilot tracks this quantity separately from full-game success.

## Matched comparison at 8,192 full games

The same command resumed D with `--rounds 32` and then `--rounds 64`. At D round 32 and C round 18, use the first six policy draws on the same 60 development maps. D's standard dashboard shows 2/180 on the first three draws and 9/540 across all nine. The matched comparison below uses 360 attempts for each arm.

| Arm | Act 1 | Act 2 | Victory | New decisions | Replay steps | Optimizer steps | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 315/360 | 107/360 | 5/360 | 2,946,042 | 0 | 18,416 | 1,936 |
| D | 317/360 | 85/360 | 6/360 | 3,680,365 | 733,416 | 27,458 | 2,660 |

D spent 37% more time in the training loop, excluding development evaluations. Its 4,096 suffixes yielded 68 wins. Only 26 of 1,024 groups had both outcomes. The observed Victory difference was +0.28 percentage points with a paired 95% bootstrap interval of −1.67 to +2.22 points across maps (10,000 resamples, NumPy seed 42). Differences in batch size, update frequency and simulation work limit attribution to sampling.
