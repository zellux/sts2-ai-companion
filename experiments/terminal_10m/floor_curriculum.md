# Arm F · Learning from scratch with a floor curriculum

## Question

Can a randomly initialized policy learn to reach deeper floors using one binary objective per round? F reuses the simulator, masked visible observations and shared 10,350,914-parameter Transformer. The run starts at seed 42 with a fresh AdamW optimizer. It uses no demonstrations, previous weights, reference policy or branching. Since both initialization and objective change, F cannot isolate the effect of either change against E.

## Collection and optimization

- Play 256 fresh Ironclad A0 games per round from training offset 12,256 onward. Hold the model and target fixed during collection. The target is external to the network. Only training games determine the next objective. Neither development nor blind maps are sampled.
- Round 1 rewards winning the first combat. Later rounds take the lower median of the previous batch's highest cleared floors, counting a failure before the first win as zero. A zero median restores the first-fight goal. When at least 90% cleared the median, advance one floor to escape a saturated discrete threshold. Goals can fall after a weaker round.
- Entering a floor counts as arrival. Winning its combat, returning to the map after a room or advancing to a later floor demonstrates clearance. Shops and events count as floors. There is no avoidance correction or Boss bonus. The first observed training Victory supplies a ceiling, updated to the minimum observed Victory floor. A goal at or above that ceiling requires actual Victory. No nominal final floor is hardcoded.
- Record the first qualifying action. Train only through that action with a single terminal 1. A natural loss before the goal gives 0. With gamma 1, all decisions in a successful prefix have return 1. Play the rest of each game for progress measurement only. A later loss never negates the hit. A later Victory never adds a second reward. Before a hit, live step limits bootstrap and unsupported truncations are excluded. The safety cap is 2,500 steps.
- Keep PPO with learning rate 0.000005, one epoch, minibatches of up to 64, zero entropy bonus and the 0.01 old-policy KL check every 32 steps and at the end. Each Boss arrival and clearance is recorded by act. Only the simulator's Victory phase counts toward real full-game wins.

## CUDA pilot and reproduction

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum --rounds 2
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum --rounds 128
STS2_TERMINAL_TEST_DEVICE=cuda env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m unittest discover -s python/sts2_rl/terminal_10m -t python
```

The second command resumes the same directory with an absolute round limit. The initial checkpoint matched every tensor of a separately seeded random model and had an empty optimizer state. All 38 tests passed on CPU and with the CUDA test configuration.

| Round | Goal | Hits | First wins | Median reached / cleared | PPO candidates / used | Decisions/s | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | First fight | 238/256 | 238 | 5 / 4 | 6,597 / 6,144 | 2,172 | 685 |
| 2 | Clear floor 4 | 206/256 | 253 | 6 / 5 | 14,038 / 10,240 | 2,136 | 674 |
| 3 | Clear floor 5 | 182/256 | 256 | 6 / 5 | 16,682 / 16,682 | 2,079 | 695 |

All 768 games ended in natural losses with no truncations. One game reached the first Boss in round 3 and lost. The high first-fight win rate predates the first update. Different goals and seeds make hit rates across rounds unsuitable as a direct measure of progress.

The [local F dashboard](../../target/terminal_10m_curriculum/index.html) tracks pre-update training outcomes. In `target/terminal_10m_curriculum/`, `runs-NNN.json` separates natural return, first hit, goal reward and prefix length. Goal codes 0 and −1 mean first combat and Victory respectively. Positive values mean clear that total floor. `state.json` points to the resumable checkpoint. `curve.json` stores round metrics. The run has no blind evaluation or ONNX export.
