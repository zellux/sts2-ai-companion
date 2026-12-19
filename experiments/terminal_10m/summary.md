# Terminal-reward Transformer v1 for Ironclad A0

See the [F5 research report](f5_analysis.md) for training trends, failure distributions, Boss identity probes and compute options.

The [F6 training log](f6.md) covers visible state, identity features and F5 initialization parity.

The [combat history training log](f5_history.md) records the R1757 warm start, preview controls and optional action effect supervision.

## Training data and model

The simulator runs Ironclad A0 from Overgrowth through Hive and Glory. The smoke run sampled 16 trajectories from `S6TR0` through `S6TR15` with the 7E combat ONNX policy and 7F macro ONNX policy. It then ran two epochs of behavior cloning on their legal action labels. Completed teacher runs also supplied undiscounted value targets. PPO sampled the student's own actions on `S6TR10000` through `S6TR10007`. All collection and probes used the Stage 6 training namespace. The Stage 6 development and blind splits stayed outside the training seed generator.

## Architecture and engineering

One **10,350,914-parameter** Transformer processes both combat and macro decisions. It uses eight pre-norm blocks, width 320, eight attention heads and a 1,280-wide feed-forward layer. The existing 7E encoders provide visible run context, hand, enemies, pile multisets, inventory and action features. The learner dynamically sizes candidate arrays, preserves the bridge's current legal action indices and masks minibatch padding in attention and in the policy distribution. A shared scorer produces one logit per candidate. The value head reads the run token and predicts the probability of eventual Victory from the current snapshot. Inputs exclude the seed, RNG state and pile order.

## Loss, update loop and debugging

The simulator emits reward 1 on explicit `victory` and 0 on every other transition. PPO uses clipped policy ratios, a value loss and an entropy bonus. Undiscounted Monte Carlo returns with `gamma=1` and `lambda=1` assign Victory credit across combat, reward and map transitions. A true ending has a zero continuation value. A live step limit bootstraps from the last observation before reset. If the simulator stops without a usable decision, PPO excludes that incomplete run because its outcome and continuation value are unavailable.

Checkpoints are written at update boundaries. They contain model and AdamW state, CPU and CUDA RNG states, and the next training seed offset. Resuming at `S6TR10004` produced a checkpoint with identical tensors, optimizer state, RNG states and counters to an uninterrupted two-update run.

## Benchmarks and trajectory checks

Measured on an RTX 4090 with PyTorch 2.10.0+cu128. Throughput covers collection, including simulator, encoding and policy inference. Memory is the PyTorch CUDA allocator peak.

| Stage | Runs | Victories | Decisions (combat / macro) | Collection decisions/s | Update time | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7E/7F collection and BC | 16 | 0 | 3,542 / 1,794 | 1,983 | 3.85 s | 916 / 1,506 MiB |
| PPO update 1 | 4 | 0 | 427 / 205 | 258 | 0.33 s | 698 / 1,506 MiB |
| PPO update 2 after resume | 4 | 0 | 441 / 193 | 213 | 0.49 s | 661 / 730 MiB |

The measured BC and PPO updates changed both heads and the shared Transformer. The eight regression tests passed on CPU and CUDA. A separate teacher probe found one Victory in 85 training-seed runs. On `S6TR100`, the bridge emitted 507 zeros and one final 1, giving all 508 decisions a return of 1. A live CUDA rollout on `S6TR10008` reached an eight-step cap, emitted eight zeros and used the final observation value of approximately 0.003162 for all eight returns. Both probes ran outside the recorded training batches. Per-run details, weight changes and input hashes are in [smoke.json](smoke.json).

The student finished eight runs with zero victories and zero truncations. This sample establishes that the pipeline runs through collection, optimization and resume. It gives no reliable estimate of win rate or improvement from PPO. The single serial bridge limits rollout throughput, and the model uses the current visible snapshot without a history buffer.

## Reproduce

Run from the worktree root with the existing dependencies.

```sh
cargo build --release --locked --offline
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python

.venv/bin/python -m sts2_rl.terminal_10m.train \
  --out-dir target/terminal_10m_smoke/initial --device cuda \
  --teacher-episodes 16 --bc-epochs 2 --ppo-updates 1 \
  --episodes-per-update 4 --ppo-epochs 2 --batch-size 64

.venv/bin/python -m sts2_rl.terminal_10m.train \
  --out-dir target/terminal_10m_smoke/resumed --device cuda \
  --resume target/terminal_10m_smoke/initial/checkpoint.pt --ppo-updates 1 \
  --episodes-per-update 4 --ppo-epochs 2 --batch-size 64

.venv/bin/python -m unittest \
  sts2_rl.terminal_10m.test_env sts2_rl.terminal_10m.test_learning
STS2_TERMINAL_TEST_DEVICE=cuda .venv/bin/python -m unittest \
  sts2_rl.terminal_10m.test_env sts2_rl.terminal_10m.test_learning
```

For the uninterrupted comparison, repeat the initial command with `--ppo-updates 2 --out-dir target/terminal_10m_smoke/uninterrupted`. For the teacher Victory, replay the same teacher pairing directly.

```sh
.venv/bin/python - <<'PY'
from combat import Combat
from sts2_rl.terminal_10m.env import FullRunEnv, TrainingSeeds
from sts2_rl.terminal_10m.learning import Teachers, episode_returns
from sts2_rl.terminal_10m.observation import RunEncoder

with Combat() as engine:
    episode = Teachers().play(FullRunEnv(engine), RunEncoder(), TrainingSeeds().at(100))
assert episode.end.terminated and episode.end.state["phase"] == "victory"
assert all(reward == 0 for reward in episode.rewards[:-1])
assert episode.rewards[-1] == 1 and (episode_returns(episode) == 1).all()
print(episode.summary())
PY
```

## ONNX export parity

Student ONNX export and parity are pending. This run validated the PyTorch checkpoint and CUDA resume. The 7E and 7F teacher ONNX packages were used as shipped.

## Behavior-cloning dev baseline

The follow-up collected 256 teacher runs on `S6TR0` through `S6TR255`. The teachers cleared Act 1 in 217 runs, Act 2 in 73 and the full run in 4. The same Transformer trained for two behavior-cloning epochs on all 93,167 decisions. Training ended at the BC checkpoint, before PPO. Collection took 47.6 seconds and training took 58.6 seconds on the RTX 4090.

Each policy ran the same 60 Stage 6 dev seeds with a 2,500-step cap. All 180 dev runs ended naturally.

| Policy | Act 1 cleared | Act 2 cleared | Victory |
| --- | ---: | ---: | ---: |
| 7E combat + 7F macro teachers | 56/60 | 22/60 | 2/60 |
| BC checkpoint, greedy | 51/60 | 17/60 | 1/60 |
| BC checkpoint, sampled | 53/60 | 20/60 | 0/60 |

The greedy checkpoint cleared `S6DEV48`. Along the teachers' dev trajectories, the checkpoint agreed with 87.1% of combat and 90.7% of macro decisions when at least two actions were legal. The full-run results show that strong agreement still leaves room for 3-Act outcomes to diverge. The sampled arm uses one policy RNG seed, so its zero victories give limited evidence about positive-reward frequency in future PPO rollouts. These checkpoints and their dev results provide a baseline for independently initialized training. The baseline inherits both teacher actions and hand-engineered features such as deck-quality signals. A teacher-free comparison can start from random weights and limit inputs to visible game fields and legal candidates. Any self-supervised warm start can use transitions collected by that agent.

The [paired dev outcomes](bc256_dev.json) include per-seed results, the checkpoint hash and training measurements. Reproduce from the worktree root.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python
.venv/bin/python -m sts2_rl.terminal_10m.train \
  --out-dir target/terminal_10m_bc256/bc --device cuda \
  --teacher-episodes 256 --bc-epochs 2 --ppo-updates 0 --batch-size 64

.venv/bin/python -m sts2_rl.terminal_10m.evaluate \
  --teacher --out target/terminal_10m_bc256/teacher_dev.json

.venv/bin/python -m sts2_rl.terminal_10m.evaluate \
  --checkpoint target/terminal_10m_bc256/bc/checkpoint.pt \
  --out target/terminal_10m_bc256/bc_dev.json

.venv/bin/python -m sts2_rl.terminal_10m.evaluate \
  --checkpoint target/terminal_10m_bc256/bc/checkpoint.pt --sample --seed 1 \
  --out target/terminal_10m_bc256/bc_sample_dev.json
```
