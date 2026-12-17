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

The [local F dashboard](../../target/terminal_10m_curriculum/index.html) tracks pre-update training outcomes. In `target/terminal_10m_curriculum/`, `runs-NNN.json` separates natural return, first hit, goal reward and prefix length. Goal codes `0`, `-1`, `-101` and `-102` mean first combat, three-act Victory, Act 1 Boss kill and Act 2 Boss kill respectively. Positive values mean clear that total floor. `state.json` points to the resumable checkpoint. `curve.json` stores round metrics. The run has no blind evaluation or ONNX export.

## Arm F 95-round pause and the pre-Boss plateau

Arm F paused safely via `STOP` after round 95 (24,320 training games in 2,759.1 seconds, zero truncations, peak allocated CUDA memory 846.9 MiB). PPO used 2,916,653 of 2,960,376 candidate transitions across 45,614 of 46,299 planned optimizer steps (five KL early stops). The resumable checkpoint is `target/terminal_10m_curriculum/tier-095.pt` (SHA-256 `60bf9ab52eda2e9f4f07e51c5260fda825448bb569e6517748d3f9cebf20d7fa`, next training offset 36,576).

| Round | Goal | Hits | Median reached / cleared | Mean cleared | Act 1 Boss (arr / pass) | Act 2 Boss (arr / pass) | Act 3 Boss arr | Entropy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | First fight | 238/256 (93.0%) | 5 / 4 | 4.00 | 0 / 0 | 0 / 0 | 0 | 1.36 |
| 5 | Clear floor 5 | 207/256 (80.9%) | 7 / 6 | 6.23 | 0 / 0 | 0 / 0 | 0 | 1.23 |
| 10 | Clear floor 6 | 186/256 (72.7%) | 8 / 7 | 7.51 | 4 / 0 | 0 / 0 | 0 | 1.15 |
| 15 | Clear floor 8 | 166/256 (64.8%) | 9 / 8 | 9.70 | 34 / 0 | 0 / 0 | 0 | 1.02 |
| 20 | Clear floor 11 | 139/256 (54.3%) | 12 / 11 | 11.00 | 58 / 4 | 0 / 0 | 0 | 1.00 |
| 28 | Clear floor 16 | 141/256 (55.1%) | 17 / 16 | 13.84 | 141 / 18 | 0 / 0 | 0 | 0.86 |
| 40 | Clear floor 16 | 190/256 (74.2%) | 17 / 16 | 15.73 | 190 / 45 | 5 / 0 | 0 | 0.76 |
| 65 | Clear floor 16 | 224/256 (87.5%) | 17 / 16 | 17.73 | 224 / 69 | 12 / 1 | 0 | 0.67 |
| 70 | Clear floor 16 | 213/256 (83.2%) | 17 / 16 | 18.56 | 213 / 91 | 21 / 1 | 0 | 0.66 |
| 78 | Clear floor 16 | 228/256 (89.1%) | 17 / 16 | 18.57 | 228 / 76 | 22 / 2 | 1 | 0.69 |
| 95 | Clear floor 16 | 211/256 (82.4%) | 17 / 16 | 17.76 | 211 / 76 | 12 / 0 | 0 | 0.78 |

Across 95 rounds, Arm F accumulated 3,919 Act 1 Boss kills, 703 Act 2 Boss arrivals, 32 Act 2 Boss kills, 9 Act 3 Boss arrivals and 0 three-act Victories. From round 28 through round 95 (**68 consecutive rounds**), however, the curriculum stayed parked on `target = 16`:

- **Pre-Boss reward truncation trap**: In Overgrowth A0, floor 16 is the pre-Boss Rest Site and floor 17 is the Act 1 Boss (`cleared == 16` in every round-95 run matched `1 in arrivals` one-for-one). Rewarding `cleared >= 16` grants `1` the instant the agent steps into the Act 1 Boss room and truncates the PPO prefix before a single Boss-combat decision is taken. Neither Boss combat nor Boss preparation (conserving HP/potions or choosing Rest/Smith at floor 16) receives direct gradient.
- **Unreachable 90% bump + stateless rollback**: Act 1 Boss arrival peaked at 228/256 (89.1%) in round 78—three games shy of 90%—and hovered at 80–87% thereafter, while Act 1 Boss kills plateaued at 26–35%. Moreover, stateless `next_target()` would immediately roll back from 17 to 16 on any round whose arrival rate dipped below 90% before kills reached 50%. The same cliff recurs before the Act 2 Boss (floor 32/33) and Act 3 Boss (floor 47/48).

## Arm F2 · Boss-gate and hysteresis curriculum

Arm F2 branches from Arm F's saved round-95 weights (`tier-095.pt`, SHA-256 `60bf9ab5...`) with a fresh AdamW optimizer and fresh disjoint training seeds starting at offset `36,576`, starting directly on explicit goal `BOSS_ACT1` (`-101`).

- **Explicit Boss-kill gates** (no hardcoded floor numbers; uses simulator `room == "Boss"` arrival/pass events): While on an ordinary floor target, if the next unpassed Act `k` Boss reaches `>= 70%` arrival **or** `>= 20%` defeat, promote directly to `Beat Act k Boss` (`-101` for Act 1, `-102` for Act 2, `VICTORY = -1` for Act 3). Only actual Boss defeat triggers the terminal `1` and ends the PPO prefix; dying to the Boss pays `0`.
- **Boss graduation**: Stay on `Beat Act k Boss` until `>= 50%` defeat that Boss, then resume Act `k+1` median floor progression (or jump directly to Act `k+1` Boss if its entry gate is already met).
- **Floor promotion & anti-rollback hysteresis**: Ordinary floors promote on `>= 75%` clearance (instead of 90%). Once promoted, `next_target_boss_gate()` holds the current target as long as hit rate stays `>= 10%` (or Boss arrival stays `>= 50%` on a Boss gate), preventing one-round rollbacks.

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum_boss --rounds 2 --boss-gate --initial target/terminal_10m_curriculum/tier-095.pt --first-offset 36576 --initial-target boss1
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum_boss --rounds 128 --boss-gate --initial target/terminal_10m_curriculum/tier-095.pt --first-offset 36576 --initial-target boss1
```

The [local F2 dashboard](../../target/terminal_10m_curriculum_boss/index.html) shows the Boss-gate threshold line (50% exit on Act 1/2 Boss, 75% promotion on ordinary floors) alongside Act 1/2/3 Boss milestones.

### F2 2-round CUDA pilot and resume

All 41 unit tests passed on both CPU and CUDA. The initial F2 checkpoint (`target/terminal_10m_curriculum_boss/initial.pt`) matched `tier-095.pt` tensor for tensor with an empty AdamW optimizer state. After verifying the two-round pilot (zero truncations, `hits == boss_passes[0]`, and ~42k–43.5k PPO transitions per round vs ~35.5k in Arm F—adding ~7,000 Act 1 Boss-combat decisions per round), F2 resumed cleanly from round 2 toward `--rounds 128`.

| Round | Goal | Hits (Act 1 Boss kills) | Act 1 Boss arr | Act 2 Boss arr / pass | Mean cleared | PPO decisions | Policy KL | Entropy | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Beat Act 1 Boss (`-101`) | 54/256 (21.1%) | 198 | 10 / 0 | 16.73 | 42,098 | 0.00310 | 0.80 | 762.6 |
| 2 | Beat Act 1 Boss (`-101`) | 65/256 (25.4%) | 208 | 14 / 1 | 17.46 | 43,545 | 0.00414 | 0.79 | 733.2 |

### F2 74-round summary (256 games/round, minibatch 64)

Switching to the explicit Act 1 Boss gate broke Arm F's 68-round plateau immediately. Within 21 rounds, Act 1 Boss kills climbed from 54/256 (21.1%) to 137/256 (53.5%), graduating automatically into Act 2 (`target = 21` at R22, `22` at R42, `23` at R50). In round 25, seed `S6TR42831` achieved the **first full three-act Victory** from the zero-teacher, zero-BC curriculum track (558 steps, 24 combats, `victory_floor = 48` learned automatically). Across 74 rounds (18,944 games in 3,289.9 seconds, 3,571,571 transitions, 55,842 optimizer steps, 0 KL early stops, 0 truncations, peak allocated CUDA memory 2,705.6 MiB), F2 logged **9,234 Act 1 Boss kills** (peak 158/256 = 61.7% in R54/R70), **3,448/434 Act 2 Boss arrivals/kills** (peak 84 arrivals in R51, 19 kills in R74), **162 Act 3 Boss arrivals** (peak 8 in R74), **8 three-act Victories** (rounds 25, 45, 51, 55, 56, 68, 72, 74) and peak mean cleared floor **23.66** (R51).

F2 paused cleanly via `STOP` after round 74 (`target/terminal_10m_curriculum_boss/tier-074.pt`, SHA-256 `af005d75d86133e1f9351a6dba9039b25ac5b7ae31515be159bccc01109839df`, next offset `55,520`) to scale up the batch size per round.

### F2-512 · Scaling to 512 games/round and minibatch 128

Because F2 at 256 games/round showed ±5 percentage-point round-to-round noise around floor 23 while using less than half the 0.01 KL budget (`0.0026–0.0058`), F2-512 doubles both games per round (`--size 512`) and minibatch size (`--batch-size 128`), forking from `tier-074.pt` with a fresh AdamW optimizer on disjoint training offsets starting at `55,520` (`--initial-target 23`, 86 rounds = 44,032 fresh games through offset 99,551).

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum_boss512 --rounds 2 --boss-gate --size 512 --batch-size 128 --initial target/terminal_10m_curriculum_boss/tier-074.pt --first-offset 55520 --initial-target 23
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum_boss512 --rounds 86 --boss-gate --size 512 --batch-size 128 --initial target/terminal_10m_curriculum_boss/tier-074.pt --first-offset 55520 --initial-target 23
```

The initial checkpoint matched `tier-074.pt` tensor for tensor with an empty optimizer state. Both pilot rounds completed cleanly (~91s/round, 0 truncations, 0 early stops, 100% of ~104k transitions optimized, peak allocated CUDA memory 5,235 MiB): R1 cleared floor 23 in 237/512 (46.3%, A1 469/294, A2 138/17, A3 7/0, KL 0.00290) and R2 in 235/512 (45.9%, A1 452/292, A2 118/16, A3 5/0, KL 0.00256). Resumed from round 2 toward 86 rounds ([local F2-512 dashboard](../../target/terminal_10m_curriculum_boss512/index.html)).

### F2-512 final 86-round summary and offline dev evaluation

F2-512 completed all 86 rounds (44,032 fresh training games through offset 99,551 in 9,482.1 seconds, 10,734,834 transitions, 83,907 optimizer steps, 0 KL early stops, 0 truncations, peak allocated CUDA memory 5,402.6 MiB). Curriculum targets climbed cleanly across Act 2: `23` (R1) → `24` (R16) → `26` (R19) → `27` (R25) → `29` (R26) → `30` (R56) → `32` (R60, Act 2 Boss door). Cumulative totals reached **30,695 Act 1 Boss kills** (peak `402/512 = 78.5%` in R72/R82; arrival peak `497/512 = 97.1%` in R43/R77), **18,002/4,232 Act 2 Boss arrivals/kills** (peak `276/512 = 53.9%` arrival in R60, **`80/512 = 15.6%`** kills in R86), **1,944 Act 3 Boss arrivals** (peak `45/512 = 8.8%` in R69), **89 three-act Victories** (peak **`6/512 = 1.17%`** in R77) and peak mean cleared floor **28.52** (R60). Final checkpoint: `target/terminal_10m_curriculum_boss512/tier-086.pt` (SHA-256 `f6b842003d80bc8fb37dbae8197547a4455735e1808fbcc711b371570bce6c41`).

Offline evaluation of `tier-086.pt` on the locked 60-map Stage 6 dev split (same seeds `1..9` as PPO1/C/D/E, zero truncations):

| Evaluation mode | Runs | Act 1 clears | Act 2 clears | Act 3 Boss arrivals | Three-act Victory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 60 | **54/60 (90.0%)** | 14/60 (23.3%) | 7/60 (11.7%) | 0/60 |
| Sampled · fixed panel (seeds 1–3) | 180 | **137/180 (76.1%)** | 26/180 (14.4%) | 10/180 (5.6%) | 0/180 |
| Sampled · expanded panel (seeds 1–9) | 540 | **405/540 (75.0%)** | **84/540 (15.6%)** | **45/540 (8.3%)** | **1/540** |

Unseen dev Act 1 (75.0%), Act 2 (15.6%) and Act 3 Boss arrival (8.3%) rates matched R86 training rates (76.8% / 15.6% / 7.4%) with essentially zero overfitting, and greedy Act 1 clears (`54/60`) surpassed the BC256 teacher-cloned baseline (`51/60`). Dev Victories remained low (`1/540`) because PPO had parked at `target = 32` for 27 rounds and had still never trained on Act 2 Boss combat or Act 3.

### F3 · Act 2 Boss gate (`-102`) with expanded disjoint training seeds (`S6TRB`)

To break the Act 2 Boss door plateau (just as F2 broke floor 16) and allow Act 3 Boss / Victory promotion later without requiring an unreachable 70% multi-act arrival rate, F3 forks from `tier-086.pt` with a fresh AdamW optimizer, an unbounded disjoint training seed prefix `--seed-prefix S6TRB` (checked against `dev`, `test` and milestone `T10A0H`), explicit `--initial-target boss2` (`-102`) and relaxed Boss-gate entry thresholds (`--boss-arrive-promote 0.50 --boss-pass-promote 0.15`, graduation unchanged at `0.50`).

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum_boss2 --rounds 2 --boss-gate --size 512 --batch-size 128 --seed-prefix S6TRB --first-offset 0 --boss-arrive-promote 0.50 --boss-pass-promote 0.15 --initial target/terminal_10m_curriculum_boss512/tier-086.pt --initial-target boss2
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_curriculum_boss2 --rounds 128 --boss-gate --size 512 --batch-size 128 --seed-prefix S6TRB --first-offset 0 --boss-arrive-promote 0.50 --boss-pass-promote 0.15 --initial target/terminal_10m_curriculum_boss512/tier-086.pt --initial-target boss2
```

All 42 unit tests passed on CPU and CUDA. `initial.pt` matched `tier-086.pt` tensor for tensor with an empty optimizer state. Both pilot rounds passed cleanly (~127s/round, 0 truncations, 0 early stops, ~149.4k transitions / 1,168 steps 100% optimized, peak allocated CUDA memory 5,421 MiB, `hits == boss_passes[1]`): R1 won 79/512 (15.4%) Act 2 Bosses + 3 Victories (KL 0.00235) and R2 won 60/512 (11.7%, KL 0.00286). Resumed from round 2 toward 128 rounds ([local F3 dashboard](../../target/terminal_10m_curriculum_boss2/index.html)).

### F3 35-round findings: rapid Boss-kill surge, sparse-horizon erosion, and auto-demotion recovery

F3 paused safely via `STOP` after round 35 (17,920 games in 4,505.9 seconds, 5,204,761 transitions, 40,603 of 40,679 planned steps, 1 KL early stop at R31, 0 truncations, peak allocated CUDA memory 5,561.7 MiB). Across 35 rounds F3 accumulated **13,084 Act 1 Boss kills**, **8,619/2,715 Act 2 Boss arrivals/kills**, **1,467 Act 3 Boss arrivals** and **112 three-act Victories** (bringing the zero-teacher, zero-BC curriculum track to **209 cumulative training Victories**).

| Round | Goal | Hits | Act 1 Boss pass | Act 2 Boss arr / pass (cond%) | Act 3 Boss arr | Victory | Mean cleared | Entropy | Policy KL |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Beat Act 2 Boss (`-102`) | 79/512 (15.4%) | 376 | 259 / 79 (30.5%) | 40 | 3 | 27.60 | 0.38 | 0.00235 |
| 4 | Beat Act 2 Boss (`-102`) | 100/512 (19.5%) | 405 | 277 / 100 (36.1%) | 53 | 3 | 29.04 | 0.38 | 0.00300 |
| 5 | Beat Act 2 Boss (`-102`) | 92/512 (18.0%) | **418 (81.6%)** | 289 / 92 (31.8%) | 45 | 3 | **29.48** | 0.36 | 0.00295 |
| 7 | Beat Act 2 Boss (`-102`) | 89/512 (17.4%) | 388 | 278 / 89 (32.0%) | 55 | **7 (1.37%)** | 28.71 | 0.34 | 0.00234 |
| 15 | Beat Act 2 Boss (`-102`) | **100/512 (19.5%)** | 389 | **292 / 100** (34.2%) | 46 | 3 | 28.92 | 0.36 | 0.00289 |
| 19 | Beat Act 2 Boss (`-102`) | 94/512 (18.4%) | 400 | 253 / 94 (**37.2%**) | 55 | 4 | 28.59 | 0.38 | 0.00313 |
| 26 | Beat Act 2 Boss (`-102`) | 73/512 (14.3%) | 347 | 226 / 73 (32.3%) | 36 | 1 | 26.54 | 0.45 | 0.00306 |
| 31 | Beat Act 2 Boss (`-102`) | 63/512 (12.3%) | 344 | 202 / 63 (31.2%) | 27 | **7** | 25.79 | 0.51 | 0.01071 (ES) |
| 33 | Beat Act 2 Boss (`-102`) | 43/512 (8.4%) | 299 | 147 / 43 (29.3%) | 23 | 1 | 23.48 | **0.58** | 0.00483 |
| 34 | Clear floor 22 (demoted) | 291/512 (56.8%) | 310 | 171 / 50 (29.2%) | 31 | 2 | 24.36 | 0.54 | 0.00437 |
| 35 | Clear floor 23 | 287/512 (56.1%) | 331 | 194 / 58 (29.9%) | 32 | 2 | 25.17 | 0.52 | 0.00220 |

F3 exposed a sharp three-phase lesson about long-horizon binary PPO:

1. **Immediate Boss-gate payoff (R1–R19)**: Training directly on Act 2 Boss combat pushed every milestone to a new record within 5–19 rounds—Act 1 Boss kills `418/512` (81.6%, R5), Act 2 Boss arrivals `292/512` (57.0%, R15), Act 2 Boss kills `100/512` (19.5%, R4/R15), conditional Act 2 Boss win rate `37.2%` (R19), Act 3 Boss arrivals `60/512` (11.7%, R6), single-round Victories `7/512` (1.37%, R7/R16/R31) and mean cleared floor `29.48` (R5).
2. **Sparse-horizon erosion with `gamma = 1.0` and no reference anchor (R21–R33)**: Because ~83–88% of episodes failed the Act 2 Boss target (`G = 0`) across ~300-step trajectories with undiscounted `gamma = 1.0`, negative returns propagated with 100% weight back to early Act 1 decisions (compounded by negative value explained variance `-0.21` to `-0.66`). Policy entropy drifted steadily upward from `0.34` (R7) to `0.58` (R33) as Act 1 kills eroded from `418` to `299` and Act 2 arrivals fell from `292` to `147`.
3. **Causal confirmation via automatic demotion (R33–R35)**: When R33 fell below both safety thresholds (`8.4% < 10%` kill and `28.7% < 50%` arrival), `next_target_boss_gate()` demoted the objective to floor 22 (`56.8%` hits). In just two dense-reward rounds (R34–R35), entropy dropped immediately (`0.58 → 0.52`), Act 1 kills rebounded (`299 → 331`), Act 2 arrivals jumped (`147 → 194`) and mean cleared floors recovered (`23.48 → 25.17`).

Preserved peak checkpoints (protected by `STOP`): `tier-005.pt` (SHA-256 `9574a207...`), `tier-015.pt` (SHA-256 `a5599c70...`), `tier-019.pt` (SHA-256 `d237759c...`), and paused `tier-035.pt` (SHA-256 `e2e25cf0...`). Planned next step (**F4**): run offline dev evaluation on F3's peak checkpoints, then replace undiscounted `gamma = 1.0` Monte Carlo with **GAE (`gamma = 0.995, lambda = 0.95`)** plus a **reference-policy KL penalty** anchored to the peak weights before resuming Act 2 Boss and Act 3 training.

### F3 pause and F4 mixed curriculum

F3 paused after round 35 at `target/terminal_10m_curriculum_boss2/tier-035.pt`. Of 17,920 full training games, 112 ended in Victory. Across the first and last ten rounds, Act 1 clears fell from 77.13% to 66.04%, Act 2 Boss arrivals from 53.22% to 39.34% and Act 2 clears from 16.45% to 12.38%. Conditional Act 2 Boss wins held at 30.90% and 31.48%. Round 33 triggered a return to floor 22. These training samples suggest a progression problem before the encounter. They do not establish forgetting.

F4 starts from F3 round 20, before the late decline (SHA-256 `95fc03401a0f2535219a4ad67a75100e5f7025197969370e088c8925ee16a8dd`). AdamW starts fresh. The first offset is 17,920 on the S6TRB training stream, beyond all 35 F3 batches. The model, optimizer settings, visible inputs, gamma 1, legal mask, KL stop and natural rollouts are unchanged. There is no teacher, replay or extra reward. Each game gets exactly one objective before collection.

| Goal | Code | First successful decision |
| --- | ---: | --- |
| Clear Act 1 | -101 | Defeat the Act 1 Boss |
| Reach Act 2 Boss | -202 | Enter Act 2 Boss combat |
| Clear Act 2 | -102 | Defeat the Act 2 Boss |
| Reach Act 3 Boss | -203 | Enter Act 3 Boss combat |

The batch marker −400 never becomes a game objective. Only the first hit pays 1. Later decisions measure all milestones and real Victory without contributing to PPO. A loss before the goal pays 0. The shared policy and critic do not receive a goal token. The critic therefore estimates a mixture of success probabilities. Longer prefixes contribute more training decisions per game.

Round 1 assigns 128 games per goal. For each milestone use all 512 training games to estimate the smoothed rate (hits + 1) / (games + 2). Let p be its mean over up to five recent rounds and q its mean over the preceding five when available. Allocate one game per goal, then distribute remaining slots by largest remainder proportional to sqrt(p × (1 − p)) + max(0, q − p), dropping the decline term when q is unavailable. This favors variable outcomes and revisits declining skills. The formula is an experimental choice. A deterministic shuffle seeded by 42 plus the number of completed rounds assigns goals before observing any new games.

```bash
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_mixed --mixed --size 512 --batch-size 128 --seed-prefix S6TRB --first-offset 17920 --initial target/terminal_10m_curriculum_boss2/tier-020.pt --rounds 2
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_mixed --mixed --size 512 --batch-size 128 --seed-prefix S6TRB --first-offset 17920 --initial target/terminal_10m_curriculum_boss2/tier-020.pt --rounds 40
```

The [F4 dashboard](../../target/terminal_10m_mixed/index.html) separates assigned hits from outcomes across all games. The fixed development baseline uses 60 maps and policy seeds 1–3 with 12 workers. The starting checkpoint cleared Acts 1 and 2 in 131 and 26 of 180 runs, reached the Act 3 Boss 11 times and won twice. All 180 runs terminated naturally. No dev outcomes enter the allocator. Compare the four fixed milestone rates and real Victory at matched checkpoints because raw assigned success varies with the mix.

The two-round CUDA pilot verified all 1,024 assignments, seed offsets, prefix boundaries and binary outcomes from the per-game logs. The initial tensors matched F3 round 20 and AdamW had no prior state. All 46 tests passed on CPU and with the CUDA test configuration. Round 3 resumed from `tier-002.pt` with the same allocation history and optimizer.

| Round | Assigned games in table order | Hits | Act 1 clears | Act 2 clears | Victories | KL | New decisions/s | Peak CUDA MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 / 128 / 128 / 128 | 191 | 385 | 67 | 2 | 0.00184 | 1,805 | 5,468 |
| 2 | 145 / 168 / 114 / 85 | 212 | 380 | 76 | 4 | 0.00202 | 1,825 | 5,438 |

Both rounds had zero truncations. The six training victories are too few to judge generalization. The baseline evaluation ran concurrently with the first rollout, so the throughput numbers are descriptive.

### F4 round 40 evaluation and continuation

The first 40 rounds sampled 20,480 training games, with 196 Victories and no truncations. Across the first and last ten rounds, Act 1 clears rose from 3,875 to 3,974, Act 2 clears from 813 to 1,016, and Victories from 31 to 64 per 5,120 games.

The matched evaluation used the same 60 Stage 6 development maps, sampled actions, 12 workers and a 2,500-step limit. The expanded panel includes the fixed panel. All reports matched the expected ordered map list, sampling seed and checkpoint hash. Round 40 SHA-256 was `eb343d1b1010f8d0ce5636d2b3132422afd6bd816ace0506154935489e942b7f`.

| Panel | Checkpoint | Act 1 clears | Act 2 clears | Act 3 Boss arrivals | Victories | Step limits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 180 | Initial | 131 | 26 | 11 | 2 | 0 |
| 180 | Round 40 | 135 | 46 | 26 | 3 | 0 |
| 540 | Initial | 389 | 70 | 41 | 9 | 0 |
| 540 | Round 40 | 403 | 129 | 77 | 14 | 1 |

Act 2 clears improved by 10.93 percentage points (paired 95% bootstrap interval +7.41 to +15.00). Victory improved by 0.93 points (0.00 to +2.04), with wins on six maps versus four. The latter interval includes zero. Resampling retained all nine draws per map for both checkpoints together (10,000 resamples, NumPy seed 42). Draw 9 on S6DEV39 reached the step cap in combat on floor 42 at round 40. It contributes an attempt and no Victory. The blind split remains sealed.

Reproduce the comparison and resume to 100 total rounds from the same worktree.

```bash
d=target/terminal_10m_mixed
for checkpoint in initial tier-040; do
  for draw in 1 2 3 4 5 6 7 8 9; do
    env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.evaluate --workers 12 --split dev --sample --seed "$draw" --checkpoint "$d/$checkpoint.pt" --out "$d/dev-$checkpoint-$draw.json"
  done
done
env PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --out target/terminal_10m_mixed --mixed --size 512 --batch-size 128 --seed-prefix S6TRB --first-offset 17920 --initial target/terminal_10m_curriculum_boss2/tier-020.pt --rounds 100
```
