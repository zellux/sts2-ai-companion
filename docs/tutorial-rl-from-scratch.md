# Slay the Spire 2 AI Companion

[Development blog (Chinese)](research.html#story-logits) · [Mechanics v3 report](../experiments/terminal_10m/mechanics_v3/index.html)

[Interactive bilingual Wiki](tutorial-rl-from-scratch.html) · [Training curves](training.html) · [Comparison](tutorial-rl-from-scratch.html#view-comparison)

# Part I · End-to-end training

## Two ways to learn a full run

**Part I · End-to-end training** starts with random weights. One policy plays cards, drafts, chooses paths and uses campfires. Start with F5 and then read the [A–E background](tutorial-rl-from-scratch.html#view-early) to see how earlier attempts assigned credit across hundreds of decisions.

**Part II · Modular training** covers [Foundation, Stages 1–6 with Stage 3 deferred](tutorial-rl-from-scratch.html#view-history), from individual fights to full runs. [Optimization, Iterations 1–16](tutorial-rl-from-scratch.html#view-stage7) covers handcrafted rewards, specialist policies, search and distillation. The [player log](tutorial-rl-from-scratch.html#view-playerlog) records how play changed.

## F through F5 · The main training path

Each stage below changes how the policy learns from a full run. The numbers are cumulative training rounds. The final columns pool the last 20 rounds of each stage.

| Stage | Rounds | End floor | Victories |
| --- | --- | --- | --- |
| F | 1–95 | 18.58 | 0.00% |
| F2 | 96–169 | 23.48 | 0.10% |
| F2-512 | 170–255 | 28.44 | 0.40% |
| F3 | 256–290 | 27.72 | 0.62% |
| F4 | 291–421 | 31.71 | 1.73% |
| F5 through R880 | 422–1,301 | 41.82 | 22.35% |

### F → F2 · Getting through the boss

The random policy won 238 of 256 opening fights. That gave the first PPO update both wins and losses. Subsequent rounds targeted the previous batch's median cleared floor. The agent spent 68 rounds near floor 16 because reaching the boss could satisfy the objective. F2 required a kill and used separate thresholds to enter and leave the boss objective.

### F2-512 → F3 · More data revealed a new problem

Doubling the batch from 256 to 512 games and the minibatch from 64 to 128 took the policy to floor 32. When F3 targeted the Act 2 boss, arrival fell from 53.22% to 39.34% between the first and last ten rounds. Win rate once there held near 31%. The loss came upstream.

### F4 → F5 · Learn more from each run

F4 resumed from F3 round 20 and distributed four objectives across games. Its last 20 rounds cleared Act 2 in 25.98% of starts. F5 kept the shared policy and used five value heads so a loss late in the run could teach several earlier successes. The 15 discarded F3 rounds still count as training effort.

[Interactive training curve](tutorial-rl-from-scratch.html#view-comparison) · [Training dashboard](training.html)

## How fast is F5 closing the gap?

F5 won 22.35% of its last 10,240 training games through R880, up 3.35 percentage points in 80 rounds. The latest shared test is still R800. On the same 600 maps, F5 won 19.00%, pure It-11 won 23.17% and It-11 with default search won 29.17%.

### What changed in 80 rounds?

| F5 training | Reach Act 3 | Win given Act 3 | Win overall |
| --- | --- | --- | --- |
| R781–800 | 69.80% | 27.22% | 19.00% |
| R801–820 | 69.56% | 29.45% | 20.49% |
| R821–840 | 70.95% | 31.66% | 22.46% |
| R841–860 | 70.16% | 29.83% | 20.93% |
| R861–880 | 71.05% | 31.46% | 22.35% |

Each row covers 20 rounds on fresh seeds. Act 3 entries rose only from 69.80% to 71.05%, while wins among entrants rose from 27.22% to 31.46%. Most of the gain came after reaching Act 3. Decks and health on entry may also have changed. R880 is still slightly below the R840 window.

### How long does an update take?

- **End-to-end PPO on the RTX 4090.** From the R800 save at 16:43:21 to R880 at 18:09:47 on 17 December 2026, F5 played 40,960 games in 86 min 26 s. The shared policy updated every 512 games, about once per 65 seconds.
- **Search and distillation on the M4 Max.** It-12 r1 spent 94 min 19 s collecting 3,000 games with search. Four epochs of distillation brought the time to a new macro policy to about 95 minutes, before evaluation. Each candidate could require 12 simulated worlds over four floors. Combat stayed fixed.

F5 processes about 15 times as many starting seeds per hour on these machines. That ratio excludes internal search simulations and measures throughput only. It-11 inherited It-10 weights and improved from 9.77% to 23.50% across five distillation rounds. The next modular change, [It-12 with potion swaps](../experiments/it12_macro/r1/dev6000.json), gained just 0.37 points over It-11 on 6,000 paired maps (95% interval −0.83 to +1.57). A fresh paired evaluation of a frozen F5 policy is needed to judge parity.

### Reading the interactive chart

The default wall-clock view uses a common origin of 21:00 PST on December 16, 2026. Each point uses the Git author time of a report, which may lag the checkpoint. The embedded `reportClock` lists the source commits. Both routes keep training through plateaus. Gaps between reports include debugging and experimentation. Connecting lines only guide the eye.

F4 and F5 show trailing 20-round training windows. Modular points show separate evaluations of It-11 r1–r7 (3,000 games each) and It-12 r1 with potion swaps (6,000 games, overall wins only). It-11 scored 23.50%, [23.40%](../experiments/it11_macro/distill_v6_dev3000.json) and [23.67%](../experiments/it11_macro/distill_v7_dev3000.json) at r5–r7 despite continued training and a change in floor weight at r7. [It-12](../experiments/it12_macro/r1/dev6000.json) scored 22.58% on a different panel. Starting policies, hardware and maps differ. Use paired evaluations to compare strength.

The training games view shows two measured curves against training games. It magnifies the interval from 30,000 to 45,000 games. F counts from random initialization. It-11 inherits It-10 weights and counts only its own 30,000 value runs and five batches of 3,000 searched runs. Its six points use separate 3,000-game evaluations. The observed curves do not intersect during their overlap. The dashed extension holds the frozen fifth result at 23.50% wins. Through F5 R880 the F curve has yet to reach that win rate. Mean floor first exceeded the frozen 38.154 at cumulative round 745 (338,176 runs). These observations cannot establish relative sample efficiency from scratch.

The alternative rounds view uses a separate evaluation panel and counts all 15 rolled-back F3 rounds. Each point pools up to 20 rounds, with a full window required for the first crossing. Act clear rates use entrants to that act as their denominator. Victory and Act 3 reach rates use all starts. Against the fixed 600-game pure It-11 reference, Act 1 first crossed at round 563, ending floor at 730, Act 3 reach at 796 and conditional Act 2 at 837. Neither Act 3 conversion nor overall wins crossed through round 1,301. These are descriptive comparisons across different seeds. The games view shows the six measured It-11 milestones on their own incremental budget.

## F · Learning From Scratch With a Floor Curriculum

A–E rewarded three-act Victory alone during full-game PPO. F changes the training objective and starts the same 10,350,914-parameter Transformer with random weights. It uses no teacher, behavior cloning, previous weights or branches. Each round plays 256 fresh training games with one fixed goal.

Round 1 asks the policy to win its first combat. Later goals use the lower median of floors cleared in the preceding training batch. A game without a first win contributes zero. At least a first win is always required. If 90% or more cleared the median floor, advance one floor. This uses game floors, including noncombat rooms. It gives no extra reward for fighting or reaching a Boss.

Entering a room is an arrival. Clearing its fight, returning to the map or advancing to the next floor confirms passage. Only actual training Victories establish the course ceiling. At that ceiling, the goal is Victory itself. Boss arrivals, Boss wins and full-game Victories are separate metrics.

At the first hit, end the PPO trajectory with a single 1. A loss before the goal earns 0. With γ = 1, the successful prefix has return 1 throughout. The simulator continues for measurement. For example, the first run won its first combat on decision 31 and lost on decision 96. Only the first 31 decisions entered the PPO pool. A later loss cannot undo the hit. PPO retains the 0.01 KL early stop.

Before any updates, the random policy won 238/256 first fights and cleared a median of four floors (mean 4.00; only 6/256 lucky runs cleared floors 10–11 by hitting mostly noncombat rooms with 2–4 combat wins). By round 28, median cleared floors reached 16 (reaching the Act 1 Boss on floor 17) with 141/256 Act 1 Boss arrivals and 18/256 kills.

Arm F paused safely after round 95 (24,320 games, zero truncations, 3,919 cumulative Act 1 Boss kills, 703/32 Act 2 Boss arrivals/kills, 9 Act 3 Boss arrivals, 0 Victories). However, it spent **68 consecutive rounds (R28–R95)** parked on `target = 16`. Floor 16 is the pre-Boss Rest Site and floor 17 is the Act 1 Boss: clearing floor 16 paid `1` the instant the agent entered the Boss room and truncated the PPO prefix before a single Boss-combat decision occurred. Act 1 Boss arrival peaked at 228/256 (89.1%) in round 78—three games shy of the 90% bump—and plateaued at 80–87%, while Act 1 Boss kills plateaued at 26–35% (peaking at 91/256 in round 70). Moreover, stateless `next_target()` would immediately roll back from 17 to 16 if arrival dipped below 90% before kills hit 50%.

[F experiment and reproduction](../experiments/terminal_10m/floor_curriculum.md) · [Local F dashboard](../target/terminal_10m_curriculum/index.html)

## F2 · Boss-Gate and Hysteresis Curriculum

F2 forks from Arm F's saved round-95 weights (`tier-095.pt`, fresh AdamW optimizer, disjoint training offsets from 36,576) to fix the pre-Boss cliff without hardcoding floor numbers:

- **Explicit Boss-kill gates**: Using engine `room == "Boss"` arrival/pass events, whenever the next unpassed Act `k` Boss reaches ≥ 70% arrival **or** ≥ 20% defeat, the curriculum promotes directly to `Beat Act k Boss` (`-101` for Act 1, `-102` for Act 2, `VICTORY = -1` for Act 3). Only defeating the Boss pays `1`; dying in the Boss fight pays `0`, so PPO directly trains both Boss combat and pre-Boss preparation (HP, potions, campfire).
- **Boss graduation & hysteresis**: A Boss gate stays active until ≥ 50% defeat that Boss, then resumes median floor progression in Act `k+1`. Ordinary floors promote at ≥ 75% (instead of 90%). Stateful hysteresis holds the current target unless hit rate collapses below 10% (and arrival below 50% on Boss gates), preventing single-round rollbacks.

F2 started on `Beat Act 1 Boss` (`-101`) at 256 games/round and immediately broke the plateau: by round 21, Act 1 Boss kills rose from 54/256 (21.1%) to 137/256 (53.5%), graduating automatically into Act 2 (`target = 21` → `22` → `23`). In round 25, seed `S6TR42831` achieved the **first full three-act Victory** on the zero-teacher, zero-BC curriculum track (`victory_floor = 48` learned automatically). Across 74 rounds (18,944 games, 0 truncations, 0 KL early stops), F2 logged 9,234 Act 1 Boss kills (peak 158/256 = 61.7%), 434 Act 2 Boss kills (peak 19/256 in R74), 162 Act 3 Boss arrivals (peak 8/256 in R74) and **8 three-act Victories** (rounds 25, 45, 51, 55, 56, 68, 72, 74).

F2 paused cleanly after round 74 (`tier-074.pt`) and scaled up to **F2-512** (`512` games/round, minibatch `128`, fresh AdamW, disjoint training offsets from `55,520`, starting on `target = 23`). Across all 86 rounds (44,032 fresh games, 10.73M transitions, 0 truncations, 0 KL early stops), targets climbed `23 → 24 → 26 → 27 → 29 → 30 → 32` (Act 2 Boss door), logging 30,695 Act 1 Boss kills (peak `402/512 = 78.5%`), 4,232 Act 2 Boss kills (peak `80/512 = 15.6%` in R86), 1,944 Act 3 Boss arrivals (peak `45/512 = 8.8%`) and **89 three-act Victories** (peak `6/512` in R77).

Offline dev evaluation of `tier-086.pt` on the 60 locked Stage 6 dev maps (0 truncations) matched training generalization with virtually zero overfitting: **greedy cleared Act 1 in 54/60 (90.0%)** (beating BC256 greedy `51/60`), `14/60` Act 2, `7/60` Act 3 Boss arrivals, `0/60` Victory; **sampled expanded (540 draws) cleared Act 1 in 405/540 (75.0%), Act 2 in 84/540 (15.6%), reached Act 3 Boss 45/540 (8.3%) and won 1/540**.

## F3 · Act 2 Boss Gate and the Sparse-Horizon Erosion Lesson

Because PPO had still never trained on Act 2 Boss combat or Act 3 (parked at `target = 32` for 27 rounds), **F3** forked from `tier-086.pt` with an unbounded disjoint seed prefix (`S6TRB`), starting directly on **`Beat Act 2 Boss` (`-102`)** with relaxed Boss-gate entry thresholds (`50% arrival` or `15% defeat`).

F3 paused safely after round 35 (17,920 games, 0 truncations, **112 three-act Victories**—bringing the zero-teacher, zero-BC curriculum track to **209 cumulative training Victories**) and revealed a crisp three-phase dynamic:

1. **Immediate Boss-gate surge (R1–R19)**: Direct gradients on Act 2 Boss combat broke every previous record within 5–19 rounds—Act 1 Boss kills hit `418/512` (81.6%, R5), Act 2 Boss arrivals `292/512` (57.0%, R15), Act 2 Boss kills `100/512` (19.5%, R4/R15), conditional Act 2 Boss win rate `37.2%` (R19), Act 3 Boss arrivals `60/512` (11.7%, R6), single-round Victories `7/512` (1.37%, R7/R16/R31) and mean cleared floor `29.48` (R5).
2. **Sparse-horizon erosion (R21–R33)**: With ~83–88% of episodes receiving `G = 0` across ~300-step trajectories, undiscounted `gamma = 1.0` propagated full negative credit back to early Act 1 decisions without any reference-KL anchor (while value explained variance stayed negative at `-0.21` to `-0.66`). Policy entropy rose steadily from `0.34` (R7) to `0.58` (R33) as Act 1 kills eroded (`418 → 299`) and Act 2 arrivals dropped (`292 → 147`, kills `100 → 43`).
3. **Causal confirmation via auto-demotion (R33–R35)**: Once R33 dropped below both safety thresholds (`8.4% < 10%` kill and `28.7% < 50%` arrival), hysteresis automatically demoted the goal to floor 22 (`56.8%` hits). Within just two dense-reward rounds (R34–R35), entropy dropped back (`0.58 → 0.52`), Act 1 kills rebounded (`299 → 331`), Act 2 arrivals jumped (`147 → 194`) and mean cleared floor recovered (`23.48 → 25.17`).

Peak checkpoints (`tier-005.pt`, `tier-015.pt`, `tier-019.pt`) remain preserved. The next planned step (**F4**) evaluates these peaks on the locked dev split and introduces **GAE (`gamma = 0.995, lambda = 0.95`) + reference-policy KL regularization** to prevent sparse long-horizon goals from eroding early-act mastery.

[F / F2 / F3 experiment notes](../experiments/terminal_10m/floor_curriculum.md#arm-f2--boss-gate-and-hysteresis-curriculum) · [Local F2-512 dashboard](../target/terminal_10m_curriculum_boss512/index.html) · [Local F3 dashboard](../target/terminal_10m_curriculum_boss2/index.html)

## F4 · One Objective per Game in a Mixed Curriculum

F3 paused after 35 rounds. From the first ten to the last ten rounds, Act 2 Boss arrivals fell from 53.22% to 39.34%. Once there, the agent won 30.90% and 31.48% of encounters. F4 starts from F3 round 20 to practice early progression alongside later fights.

Before each round, assign one goal per game. The first 512 games split equally among defeating the Act 1 Boss, reaching the Act 2 Boss, defeating it and reaching the Act 3 Boss. Only the first hit earns 1. The rest of the game measures progress. Real Victory is counted separately.

Later rounds favor milestones with variable results or falling success rates. The scheduler uses only full training games. Compare the rates across all games because the mix can change. The fixed development baseline cleared Act 1 in 131/180 attempts, Act 2 in 26/180 and all three acts in 2/180.

[F4 sampling and results](../experiments/terminal_10m/floor_curriculum.md#f3-pause-and-f4-mixed-curriculum) · [Local F4 dashboard](../target/terminal_10m_mixed/index.html)

## F5 · Five heads and a shared policy

### Where did Act 3 improve?

In R781–800, 7,148 games reached Act 3, 6,607 reached its boss and 1,946 ended in victory. In R861–880 the counts were 7,276, 6,742 and 2,289. Boss arrival among Act 3 entrants barely moved from 92.43% to 92.66%. Wins among boss arrivals rose from 29.45% to 33.95%. Decks, health and boss mix may differ between these training windows, so the change cannot be attributed to combat decisions alone.

In a separate R533 test, adding search only at the final boss moved greedy play from 88/500 to 92/500. This was inconclusive and is separate from the F5 training curve. [Paired test](../experiments/it12_boss_distill/paired_533.md)

## What can a loss teach the policy?

An Ironclad loss at the Act 3 boss earns the same terminal zero as an Act 1 death. F4 sampled one goal per game, so it might only learn that Act 1 was cleared. F5 supervises five value heads on that run. Here the outcomes are **1, 1, 1, 1, 0** for beating the Act 1 boss, reaching and beating the Act 2 boss, reaching the Act 3 boss and winning. The policy still learns which cards to take.

**Each round collects 512 runs.** F5 inherits the shared eight-layer Transformer and policy from F4 round 131. Two critic warmup rounds let the new heads learn binary cross-entropy targets before their errors guide the policy. Compute GAE per head (γ = 0.996, λ = 0.95), then mix advantages with adaptive weights, reserving at least 25% for victory. PPO uses a learning rate of 0.000005 and a KL target of 0.01.

## From One Forward Pass to a Full-Run PPO Update

### One observation, two outputs

The simulator lists the legal actions for each decision. A specific card and its target form a combat candidate. Taking a relic becomes a candidate on the relevant reward screen. The simulator resolves effects such as drawing cards.

At a campfire, the **policy head** might assign 30% to Rest and 70% to Smith. During training, the agent samples one action and observes the new state after executing it. In the same forward pass, the **value head** might output `V(s)=5%`, the estimated chance of winning from this state under the current policy. This estimate already accounts for the probability of choosing either action. After Rest, the next forward pass estimates the value of the new state with updated HP.

### Calculate the return and compare it with the prediction

The simulator emits a reward at each step. Here a three-act Victory pays `1`, and the other steps pay `0`. With `gamma=1`, every decision in a completed winning run has return `G=1`, and every decision in a completed loss has `G=0`. Adding rewards for floors or act clears would also put those outcomes into the objective. In this experiment they serve as diagnostic measurements, and the final Victory defines the training reward.

| Run outcome after sampling Rest | Original value estimate | Return G | Raw advantage G − V(s) |
| --- | ---: | ---: | ---: |
| Victory | 0.05 | 1 | +0.95 |
| Loss | 0.05 | 0 | −0.05 |

The positive advantage means the run that sampled Rest turned out much better than expected. Estimating how Rest compares with Smith requires many attempts in similar situations.

### Follow the game timeline and backpropagate through the network

1. **Calculate returns along the game timeline.** Collect each observation, action, old action probability, value estimate and environment reward. Once the batch of runs ends, compute the return and advantage for each recorded decision. At a live step cap, estimate the remaining return from the final visible observation.
2. **Backpropagate through the network.** Run the saved observations through the model again. PPO compares the sampled action's probability under the new and old policies and clips the incentive to move too far on one batch. The policy loss and the value prediction loss both send gradients into the shared Transformer. The advantage supplies a sample signal, and the final parameter change depends on the batch, clipping and learning rate.

Earlier versions of both approaches used PPO. The modular 7E combat policy scored fight outcomes, HP loss and damage. The 7F macro policy also rewarded act clears and upgrades. It-11 and It-12 instead distilled search choices into the macro policy. In end-to-end PPO, A–E used only the final outcome. F5 combines advantages from five milestones to update one shared policy. [7F reward rules](#stage-7f--loop-proof-campfire-shaping--hooked-max-energy).

## Study Note: Advantage and GAE (Generalized Advantage Estimation)

### 1. What is Advantage? ("How much better than expected was this move?")

$$A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$$

- **$V(s_t)$ (the Critic baseline)**: from the current board state, what is our average chance of winning under the current policy?
- **$Q(s_t, a_t)$**: what is our chance of winning *after specifically taking action $a_t$*?

Why not train directly on the final win/loss return $G \in \{0, 1\}$ without subtracting $V(s_t)$? Compare two Slay the Spire 2 situations:

| Situation | Critic baseline $V(s)$ | Run outcome $G$ | Advantage $G - V(s)$ | Intuitive update |
| --- | ---: | ---: | ---: | --- |
| High-roll deck (4 energy + strong scaling), sloppy Strike | 0.85 | 1 (Win) | **+0.15** | Mild credit — the deck was already favored |
| High-roll deck, threw the run | 0.85 | 0 (Loss) | **−0.85** | Strong penalty — blew a winning position |
| Weak deck, clutch line pulls off an upset | 0.05 | 1 (Win) | **+0.95** | Strong reinforcement — beat the odds |
| Weak deck, lost as expected | 0.05 | 0 (Loss) | **−0.05** | Tiny penalty — don't over-punish an already doomed state |

Subtracting an accurate baseline separates **how good the move was** from **how lucky or strong the starting state already was**. Conversely, if the Critic is inaccurate — as in F4, where a single goal-blind value head tried to predict a mixture of 4 hidden goals (`Act 1 Boss` at 82% vs `Arrive Act 3` at 16%) and got `explained_variance ≈ −0.55` — subtracting a broken baseline *adds* variance instead of removing it.

### 2. TD Error ($\delta_t$): catching good and bad moves immediately

The building block of temporal-difference learning is the **1-step TD residual**:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

In a terminal-reward STS2 run, intermediate steps have $r_t = 0$, so $\delta_t \approx \gamma V(s_{t+1}) - V(s_t)$. In plain language: **"Right after I took this action, did my estimated win chance jump up or crash?"**

- Before a campfire, $V(s_t) = 30\%$. After Smithing a key card, $V(s_{t+1}) = 34\%$ $\implies \delta_t \approx +4\%$ (immediate positive feedback).
- Against a Boss, forgetting to block a 40-damage hit drops win chance from $45\%$ to $12\%$ $\implies \delta_t \approx -33\%$ (caught red-handed immediately, instead of waiting 200 steps for the eventual death).

### 3. Pure Monte Carlo vs 1-Step TD vs GAE

| Estimator | Formula | Bias / Variance trade-off | Practical impact in 400-step STS2 runs |
| --- | --- | --- | --- |
| **Pure Monte Carlo (MC)** *(F1–F4 `learning.py`)* | $G_t - V(s_t) = \sum_{l=0}^{T-t-1} \delta_{t+l}$ *(for $\gamma=1$)* | Zero bias (trusts only real outcome), **highest variance** | An Act 1 floor-1 Strike absorbs noise from 399 later draws, events, and Act 3 Boss mistakes (the root cause of F3's sparse-horizon erosion). |
| **1-Step TD** | $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ | **Lowest variance**, high bias if Critic is wrong | Pinpoints the exact turn a mistake happened, but fails badly whenever $V(s)$ is noisy. |
| **GAE ($\gamma, \lambda$)** | $\hat{A}_t = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l \delta_{t+l}$ | Smooth **bias–variance dial** controlled by $\lambda \in [0, 1]$ | Credits the next ~12–20 steps heavily (a full fight or nearby floors) while letting $V(s_{t+k})$ carry long-horizon value smoothly. |

Computing GAE backward from the end of a trajectory is a one-line recurrence:

```python
# Backward pass from t = T - 1 down to 0
gae = 0.0
for t in reversed(range(T)):
    delta = rewards[t] + gamma * next_values[t] * (1.0 - done[t]) - values[t]
    gae = delta + gamma * gae_lambda * (1.0 - done[t]) * gae
    advantages[t] = gae
```

- **$\gamma$ (discount factor, e.g. `0.996`)** sets the **horizon radius** ($\approx \frac{1}{1-\gamma} = 250$ steps): far enough to connect Act 1/2 deckbuilding to Act 3 outcomes without slamming 400-step-away noise at 100% weight onto floor 1.
- **$\lambda$ (GAE smoothing, e.g. `0.95`)** interpolates between 1-step TD ($\lambda = 0$) and Monte Carlo ($\lambda = 1$). With $\gamma = 0.996, \lambda = 0.95$, each future step decays by $\gamma\lambda \approx 0.946$ (half-life ~12–13 decisions).
- **Why Critic warmup comes first (F5 lesson)**: because $\delta_t$ uses $V(s)$ as the step-by-step referee, enabling GAE on a freshly initialized Critic (`explained_variance ≤ 0`) injects garbage signals into the policy. Running 1–2 rounds of Critic-only warmup until `explained_variance` turns clearly positive turns GAE into a sharp turn-by-turn win-rate radar.

## When does F5 pull ahead?

**F5 pulls ahead on floor depth. The modular policy still wins more games.** On these maps R800 ends 3.37 floors higher than pure It-11 on average, yet wins only 114 games against 139. F5 reached Act 3 in 412 runs and won 27.7% of those. Pure It-11 reached Act 3 in 350 runs and won 39.7% of those. Different entry decks and health can contribute to this gap, so it cannot isolate boss play.

| It-11 | First higher floor | Lower bound > 0 | First higher win rate |
| --- | --- | --- | --- |
| Pure | R300 | R400 | — |
| Default search | R400 | R600 | — |
| Search H8 | R600 | — | — |

**Against pure It-11**, R300 (325,888 runs) first led by 0.46 floors. R400 (377,088 runs) led by 1.72 (+0.49 to +2.97). The first positive interval against default search came at R600 (479,488 runs).

Checkpoints are spaced 100 rounds apart. The first higher mean and the first positive 95% paired interval can occur at different checks. A dash means no observed lead. A lead can reverse and the exact crossing game is unknown.

## 600 shared seeds

| Policy | Runs¹ | End floor | Win rate |
| --- | --- | --- | --- |
| F5 R100 | 223,488 | 34.60 | 3.83% |
| F5 R200 | 274,688 | 36.04 | 9.50% |
| F5 R300 | 325,888 | 38.32 | 14.50% |
| F5 R400 | 377,088 | 39.57 | 17.00% |
| F5 R500 | 428,288 | 39.64 | 19.00% |
| F5 R600 | 479,488 | 40.62 | 13.33% |
| F5 R700 | 530,688 | 40.86 | 19.00% |
| F5 R800 | 581,888 | 41.22 | 19.00% |
| It-11 Pure | 45,000+ | 37.855 | 23.17% |
| It-11 Default search | 45,000+ | 39.270 | 29.17% |
| It-11 Search H8 | 45,000+ | 40.363 | 29.33% |

¹ F5 includes the F series. It-11 counts only known runs in that iteration. Search adds inference cost. These totals cannot establish relative sample efficiency.

## How large are the R800 differences?

Against default search the mean gain is 1.95 floors (+0.78 to +3.15). Against horizon 8 it shrinks to 0.86 (−0.29 to +2.01), consistent with a tie. Against pure It-11 the win rate trails by 4.17 percentage points (−8.33 to 0.00).

Ironclad A0 on development seeds S11SC0–599, once per seed and policy, capped at 5,000 steps. F5 samples at T=1 without search. Archived It-11 uses frozen It-09 combat and round-five macro decisions with the original greedy choices and heuristics. Inference modes differ. Resample seed pairs 10,000 times and take the 2.5th and 97.5th percentiles. Intervals are pointwise, without multiple-testing correction or independent training replicates.

## How many runs did the modular route use?

The modular route also trains neural networks. It-11 used 30,000 runs for run value and 3,000 searched runs per distillation round. Each row uses a separate 3,000-game development evaluation without search. Earlier iterations and internal search simulations are excluded.

| Round | It-11 runs | End floor | Win rate |
| --- | --- | --- | --- |
| r1 | 33,000 | 39.54 | 9.77% |
| r2 | 36,000 | 39.92 | 13.00% |
| r3 | 39,000 | 39.40 | 17.13% |
| r4 | 42,000 | 38.69 | 20.43% |
| r5 | 45,000 | 38.15 | 23.50% |

From round two to five the mean ending floor falls while the win rate rises from 13.0% to 23.5%. Selecting solely by floor depth would miss that improvement.

[Paired data and intervals](../experiments/terminal_10m/it11_comparison.json) · [Iteration 11 method](tutorial-rl-from-scratch.html#en-s11-intro)

### Reproducing the comparison

Run the following from the repository root with CUDA and the F5 checkpoints in the local training directory. The evaluator uses FP32, resets the Torch seed to 110800 per checkpoint and collects three batches of 200. The JSON includes checkpoint hashes, ending floors and zero-based victory indices in seed order. [Archived It-11 runs](../experiments/it11_search/leaf_scoring_r5_600.json) supply the baselines. See the [It-11 summary](../experiments/it11_final/summary.md) for the distillation protocol. F5 was evaluated in PyTorch. ONNX parity for these checkpoints remains unverified.

```sh
#!/usr/bin/env bash
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -- 100 200 300 400 500 600 700 800
.venv/bin/python -m sts2_rl.terminal_10m.compare_it11 "$@"
.venv/bin/python -m sts2_rl.terminal_10m.compare_it11 --report "$@"
```


# A–E · Early attempts

F reset the weights and made the first goal attainable within a single fight. [F5 learns from multiple milestones](tutorial-rl-from-scratch.html#en-f5-detail).

**A–E began from a policy warm-started with behavior cloning.** Teacher actions supplied cross-entropy targets during warmup. Later full-run PPO used the student's own games with a reward for victory. The five experiments explored how to keep learning when most returns were zero.

- **A and B** tried training with and without an entropy bonus. The policy lost early combat skills in both cases.
- **C** stopped an update early at a KL threshold of 0.01. The policy moved more slowly but won only 2 of 180 development games at round 41.
- **D** replayed four continuations from a shared start. All four lost in 1,270 of the first 1,312 groups.
- **E** revisited states from the agent's own wins. This produced more varied continuations, yet the fixed panel yielded only 7 wins in 180 games.

F reset the weights and made the first training goal attainable within a single fight.

<details>
<summary>Original experimental notes</summary>

## Training Data and Architecture

The **Terminal Reward** track gives 1 for three-act Victory and 0 for every other step. One 10,350,914-parameter Transformer handles Ironclad A0 combat, rewards, pathing and campfires. Eight layers process visible state and legal candidate tokens. The policy head scores actions with padding masked, and the value head estimates the chance of winning the run from the run token.

[Jump to Advantage & GAE study note](#study-note-advantage-and-gae-generalized-advantage-estimation) · [Jump to the D training loop and a replayed example](#d--why-play-four-continuations-from-the-same-state) · [F · Random initialization and adaptive floor goals](#f--learning-from-scratch-with-a-floor-curriculum)

## Terminal-reward Transformer v1

On December 15, 2026, the 7E combat and 7F macro teachers supplied 16 runs on Stage 6 training seeds. Behavior cloning preceded two PPO updates on eight student runs. Only explicit Victory pays 1, with `gamma=1` and zero reward on all other steps. Returns carry across fights, and a live step limit bootstraps from the last visible decision. A simulator stop without an actionable observation leaves the unfinished PPO trajectory without a usable target.

The RTX 4090 smoke ran at 213–258 student decisions/s with 916 MiB peak allocated during behavior cloning. The student won 0/8. CUDA resume matched the uninterrupted checkpoint tensor for tensor. In a separate teacher replay, `S6TR100` won with 507 zero rewards and a final reward of 1. Student ONNX export and parity are pending. [Smoke report and reproduction commands](../experiments/terminal_10m/summary.md).

## 256-Run Behavior Cloning and First Dev Victory

On December 15, 2026, the teachers collected 93,167 decisions on `S6TR0` through `S6TR255`, including four Victories. RTX 4090 collection took 47.6 seconds and two behavior-cloning epochs took 58.6 seconds. Each policy played the same 60 Stage 6 dev seeds. The student checkpoint was saved before PPO updated its weights.

| Policy | Act 1 cleared | Act 2 cleared | Victory | Truncations |
| --- | ---: | ---: | ---: | ---: |
| 7E combat + 7F macro teachers | 56/60 | 22/60 | 2/60 | 0 |
| Shared Transformer, greedy | 51/60 | 17/60 | 1/60 | 0 |
| Shared Transformer, sampled | 53/60 | 20/60 | 0/60 | 0 |

The greedy policy won on `S6DEV48`. The sampled policy used one policy RNG seed and saw zero positive returns in its 60 runs. [Training settings and reproduction commands](../experiments/terminal_10m/summary.md#behavior-cloning-dev-baseline) · [Per-seed outcomes](../experiments/terminal_10m/bc256_dev.json).

## Terminal PPO and the 20% A0 Victory Line

A 512-run behavior-cloning continuation used seed-generated maps, rewards and encounters. Its six winning demonstrations received four times the policy-loss weight. Three 64-run PPO updates collected four, zero and one Victories. The first checkpoint won 3/60 when sampled on dev. The frozen checkpoint entered Act 3 on 36/100 of the original Stage 6 blind seeds and won 0/100. A separate 256-run PPO update collected five training Victories and then won 1/60 greedy and 0/60 sampled on dev.

The first absolute milestone is **20 three-act Victories in 100 newly locked runs** on Ironclad A0 starting in Overgrowth. Development runs track progress. The checkpoint, decision rule and sampling seed are frozen before evaluation, and the fresh holdout remains unevaluated. [Trial results and reproduction commands](../experiments/terminal_10m/a0_ppo_progress.md).

## Matched Act 3 Boss Entries

A read-only replay of all 256 training runs from the original collection checkpoint reproduced every episode summary. **75 reached Act 3, 55 reached an Act 3 Boss, and 5 won.** Of the 70 Act 3 losses, 50 ended at a Boss, 12 in a normal fight and 8 at an Elite. At the first Act 3 Boss, winning runs averaged 2.6 potions and 25.8 cards. Runs ending at a Boss averaged 1.74 potions and 30.3 cards. These are observational differences. [Training rollout replay results](../experiments/terminal_10m/a0_act3_replay.json).

At each of the 55 training entries we fixed the deck, HP, potions and simulator state. Frozen PPO1 won 2/55 with greedy actions (3.6%) and 20/440 with sampling (4.5%). The gain was 0.9 percentage points, with a paired 95% bootstrap interval of −2.0 to +4.1 points across entries. Six entries yielded at least one win in eight samples. That measures coverage across retries. The single-attempt advantage remains uncertain. [Paired results](../experiments/terminal_10m/a0_act3_matched.json).

## Four Rounds of Act 3 Boss PPO

We trained PPO1 for four rounds on the 55 training entries. Each round collected two new attempts per entry with fixed weights, then shuffled only post-entry decisions into minibatches of up to 64. Each minibatch triggered one backward pass and one AdamW step. The four rounds produced 14,701 decisions and 232 optimizer steps. Only final Victory paid 1.

On those same entries, sampled wins rose from 20/440 to 24/440 but the number of entries with a win fell from six to five. Across the same 60 dev seeds sampled three times each, Boss arrivals rose from 30 to 34 and full-run victories fell from 7/180 to 5/180. With so few wins the effect remains uncertain. PPO1 remains the baseline. [Results and reproduction](../experiments/terminal_10m/a0_boss_ppo.md).

## Parallel Collection and Boss PPO on 2,000 Runs

Six Python processes shared one RTX 4090. Collection took 218 seconds across five jobs. Frozen PPO1 reached 362 distinct Act 3 Boss entries in 2,000 new training runs. Four PPO rounds used each entry once, with 11,999 post-entry decisions and 190 optimizer steps. On the same 60 dev seeds sampled three times each, Boss arrivals rose from 30 to 33 and victories fell from 7/180 to 5/180. The small win counts leave the effect uncertain. We kept PPO1 as the baseline. [Throughput and reproduction](../experiments/terminal_10m/a0_pool2k.md).

## Adaptive Full-Run PPO Learning Curve

Starting from PPO1, full-run terminal PPO samples 256 runs per round. After four comparable checks, it doubles the batch up to 1,024 if the latest two checks together gain at most one win over the preceding two. Every checkpoint evaluation retains 180 fixed dev attempts on 60 maps. Larger batches add policy draws for totals of 360 or 540. The chart marks changes in training volume and map reuse. A flat window triggers measurement changes and still leaves the long-term ceiling uncertain. [Experiment and local dashboard guide](../experiments/terminal_10m/adaptive_curve.md).

With a 0.01 entropy bonus, A fell from 147/180 Act 1 clears at 4,096 training games to 17/180 at 6,144. B restarted from PPO1 with the bonus disabled and action sampling retained. It cleared Act 1 in 156/180 attempts at 6,144 games, then 72/180 at 22,528 and 18/180 at 43,008. B paused after 163,520 games. Removing the bonus delayed the decline in this run. The cause remains open.

## PPO With KL Early Stopping

Why can loss fall as play gets worse? In round 32, B lost all 1,024 training games. Every return was zero. A value head predicting nearly zero achieved a loss of 9.37 × 10⁻⁷. The policy won 0/180 fixed dev games. Read the loss curves alongside Act 1 clears and three-act Victories.

C restarts from PPO1 and follows B’s batch sizes and evaluation schedule through round 168. Every 32 optimizer steps and at the end of the batch, we compare legal action probabilities before and after updating on 512 fixed decisions sampled from that batch. When mean KL(old ‖ current) reaches 0.01, we keep the latest weights and skip any remaining steps for that batch. We log KL from frozen PPO1 separately to track cumulative drift. Only final Victory earns a reward.

In round 1, KL reached 0.01015 after 800 of 1,458 planned steps. Round 2 completed all 1,433 steps. Fixed dev Victories went from 7/180 at baseline to 2/180 and 6/180.

At 22,528 games (round 32), B cleared Acts 1 and 2 in 72 and 3 of 180 attempts. C cleared them in 160 and 60. Three-act Victories were 0/180 for B and 2/180 for C. Including additional draws on the same 60 maps, B won 0/540 and C won 8/540 (1.48%). C stopped early in 27 of 32 rounds and took 25,456 of 125,307 planned optimizer steps. C preserved early progress at this checkpoint. Three-act performance remains below the 20% goal. C paused after 31,744 games. Victories rose from 4/540 to 7/540 in the last check, within recent variation. [Local C dashboard](../target/terminal_10m_kl/index.html#loss)

[Experiment and local charts](../experiments/terminal_10m/adaptive_curve.md#kl-early-stopping)

## D · Why Play Four Continuations From the Same State?

C usually observed one outcome per state in a full game. D asks **whether several attempts from the same state help the agent learn to win more full games.** Four draws are a pilot setting that balances the number of starts against repeated attempts. Both start from PPO1. Teachers contributed only to the earlier warm start. D keeps the shared Transformer, KL early stopping and zero entropy bonus. Only three-act Victory earns 1. Every other step earns 0, with γ = 1.

### One Round Collects 256 Full Games and 128 Continuations

1. **Play 256 full games.** Hold the policy fixed and use fresh training seeds. After the first action, sample one state uniformly per eligible run from decisions with at least two legal actions. Neither outcome, floor nor enemy type affects selection.
2. **Choose 32 starts.** The first round uses 32 fresh starts. Later rounds draw 16 fresh starts and 16 from earlier full games. Continuations never populate the archive. Each record stores a training seed offset, action prefix, state fingerprint and source round.
3. **Play four times from each start.** Replay the prefix in the simulator and verify the state fingerprint. The current policy samples legal actions using visible observations. Choices can repeat. The original 2,500-step cap includes replayed actions.
4. **Run one PPO round.** Shuffle full-game decisions together with newly sampled suffix decisions. Each minibatch of up to 64 decisions gives one optimizer step. Check policy KL every 32 steps and at the end. At 0.01 or above, skip any remaining steps in this round. The next collection uses the updated policy.

### Replay example · Revisiting a Round 1 loss in Round 5

The original run on training seed `S6TR12335` lost at step 598. In round 5, replaying 539 actions restored combat on floor 46 in Act 3 with six legal actions. All four draws began here.

**Draw 1 · Victory** · 61 new steps · G = 1

**Draw 2 · Loss** · 56 new steps · G = 0

**Draw 3 · Victory** · 61 new steps · G = 1

**Draw 4 · Loss** · 53 new steps · G = 0

The four suffixes contributed **231 new decisions**. Each started with the same value estimate V(s). The first decision had raw advantage `1 − V(s)` on winning draws and `0 − V(s)` on losing draws. Replaying 539 actions added no training examples and left the original loss intact.

Two wins in four draws describe this start only. Later choices can also differ, so the outcomes cannot identify the best first action. PPO computes return minus the value estimate at each decision and normalizes advantages across the combined batch. The four draws receive no ranking or extra reward.

### How Many Optimizer Steps Fit in One Round?

Round 5 collected 92,045 decisions from full games and 21,231 from continuations. One pass over all 113,276 decisions would take 1,770 minibatches of up to 64. At step 512, KL reached 0.01036 and triggered early stopping. Only 32,768 decisions contributed to gradient updates. The 231 example decisions entered the pool. The logs do not identify which were used.

### Reading the D Curves

The horizontal axis counts full starts. Each round adds 128 continuations, with longer ones contributing more decisions. **Three-act win rate uses full development games only.** Each of 60 maps receives three draws on the fixed panel and nine on the expanded panel, including the first three. Blind seeds remain sealed.

First 24 rounds of D · Cumulative sampling counts and per-checkpoint dev results

| Round | Full starts | Suffixes | Mixed starts | Fixed wins | Expanded wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | — | 7/180 | 13/540 |
| 4 | 1,024 | 512 | 2/128 | 4/180 | 11/540 |
| 8 | 2,048 | 1,024 | 8/256 | 2/180 | 7/540 |
| 16 | 4,096 | 2,048 | 13/512 | 3/180 | 9/540 |
| 24 | 6,144 | 3,072 | 21/768 | 3/180 | 10/540 |

Each group contains four draws. Across 24 rounds, 741 groups always lost, six always won and **21 (2.7%) had both outcomes**. Within-state outcome contrasts were scarce. All-win and all-loss groups still participated in PPO. Development wins show no consistent gain yet.

Training work at 6,144 full starts

| Arm | Rounds | New decisions | Replay steps | Optimizer steps | Fixed wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 14 | 2,212,801 | 0 | 17,936 | 2/180 |
| D | 24 | 2,762,889 | 549,136 | 20,211 | 3/180 |

C increases the number of full games per round. D keeps it at 256. D collected 568,134 new suffix decisions and spent another 549,136 simulator steps reconstructing starts. Compute and update frequency differ between arms. One extra fixed-panel win cannot establish a benefit from branching.

[Sampling design and experiment files](../experiments/terminal_10m/branch_sampling.md) · [Local D dashboard](../target/terminal_10m_branches/index.html#loss)

## E · Self-Generated Success Replay

D paused after round 45. In the first 41 rounds, four continuations produced both outcomes for 5 of 16 starts from winning games and 29 of 1,296 from losing games. With only 16 starts from wins, this observation motivated a sampling experiment. It cannot establish a causal effect.

E restarts from the same PPO1 checkpoint as D. Each round it plays 256 full training games and archives complete action paths only for its own victories. It draws 16 ordinary starts, then samples up to 16 distinct remaining winning paths from the cumulative pool. Each selected path contributes a random decision with multiple legal actions. Ordinary starts fill shortages and appear in a separate row.

The simulator verifies each prefix. The current policy plays four fresh continuations per start. The original win gives the continuation no credit. The first round produced one winning path, and its four draws split evenly between wins and losses. The other 31 starts all lost four times. Only full development games measure progress toward the 20% target.

Through round 10, 63 of 117 self-won starts had both outcomes, compared with 2 of 160 ordinary starts and 0 of 43 fallback starts. The pool held 39 winning games and paths could recur. Full development wins were 4/180 at round 10 against 7/180 at baseline. More mixed groups have yet to translate into a clear gain from full starts.

[Experiment and checkpoint log](../experiments/terminal_10m/success_replay.md) · [Local E dashboard](../target/terminal_10m_success_replay/index.html)

E stopped at round 12 with 46 wins in 3,072 full training games. The final development evaluation won 16/540 against 13/540 at baseline. Both fixed panels won 7/180. The small rebound leaves the effect on full-game success uncertain.

## Pretraining from the Agent's Own Runs

After the A0 milestone, a future experiment can start from random weights and pretrain on the agent's own trajectories, for example by predicting the next visible state. Inputs use visible game fields and legal actions, with handcrafted deck-quality features excluded. Full-run PPO retains the Victory-only reward. The comparison uses the same dev split and simulator-step budget as the behavior-cloning baseline.

</details>

# Part II · Modular training

## Global roadmap · Foundation and Optimization

- **Capability progression**: Follow Stages 1–6 from [single-combat basics](tutorial-rl-from-scratch.html#stage1-overview) to the [live desktop advisor](tutorial-rl-from-scratch.html#stage3-overview) to [full 3-Act runs](tutorial-rl-from-scratch.html#stage6-overview).
- **Win-rate progression**: Jump directly to [Stage 5 Act 1 clear ablations](tutorial-rl-from-scratch.html#s5-ch1), [Stage 6 3-Act baseline](tutorial-rl-from-scratch.html#s6-ch1), and [Iteration 1 Multi-Act fine-tuning](tutorial-rl-from-scratch.html#s7a-results). Standalone combat win rates and full 3-Act clear rates are always reported separately.
- **Reference**: Includes the RL Engineering Playbook and STS2/RL Glossary. [Browse the game reference library](refs/index.html) to preview tooltips and copy HTML for a visualization. See the [integration and export guide](refs/README.md).

| Stage | Status | Key Milestone | Actual In-Game Result | Player Lens: What Strategy Did the AI Actually Learn? |
| --- | --- | --- | --- | --- |
| **Stage 1 · Combat Basics** | **Done ✓** | 🏁 **First 100% win-rate neural combat policy** | 10 Ironclad starter cards vs 16 Act 1 normal encounters: **100.0% win rate on 500 blind fights**, losing only **6.2 HP/fight** (9.3 HP cleaner than Heuristic). | Core turn-by-turn fundamentals: sequence Bash before Strikes, decide when to block vs race lethal, focus-fire multi-enemy rooms, and win with maximum HP intact. |
| **Stage 2 · Full Pool & Elites/Bosses** | **Done ✓** | 🏁 **First zero-shot wins vs never-seen Elite & Boss** (`Byrdonis 98.3%`, `Vantom 75.0%`) | All 85 Ironclad cards (+ upgrades), 126 relics, 48 potions, chipped-HP starts, and Act 1 Elites/Bosses: **90.4% blind win rate** (Elites **92.7%**, Bosses **76.7%**). | Synergy & tactical judgment: Strength/Block/Draw/Exhaust combos, mid-combat card-selection popups (`Status::Decision`), and life-saving potion timing. |
| **Stage 4 · Act 1 Full-Run Bridge** | **Done ✓** | 🏁 **First end-to-end 17-floor Act 1 clear** (`5×` clear jump vs rule combat) | Wired full Act 1 (`Neow → Map → Combats → Rewards → Campfires → Shops → Boss`). Holding macro rules fixed across 140 blind seeds lifted Act 1 clear **7.1% → 19.3% → 35.7%**. | Cross-combat resource discipline: protect HP across floors and hold potions in hallway fights for Elites and the Act Boss. |
| **Stage 5 · Macro Decision RL** | **Done ✓** | 🏁 **First pure-RL macro brain (`77.1%` Act 1 clear)** | On the same 140 blind seeds, letting an RL macro brain control drafting, pathing, campfires, and shops vaulted Act 1 clear to **77.1% (+41.4%)**, trimming decks to ~16 cards. | True Spire macro play: skip mediocre cards to stay lean, read map risk, balance Rest vs Smith, and stock up on boss potions at shops. |
| **Stage 6 · Full 3-Act E2E Baseline** | **Done ✓** | 🏁 **First crash-free 51-floor full 3-Act pipeline** (`0%` crashes/truncations) | Complete 51-floor 3-Act loop (`Overgrowth → Hive → Glory → Victory`), **0% crashes/truncations**, locked 100 blind 3-Act seeds (`Act 1: 70%`, `Act 2: 5%–6%`, `3-Act Victory: 0%–1%`). | Verified full 3-Act execution first, then X-rayed why 65% of runs died in Act 2: unseen Act 2/3 fights + arriving in Act 2 with only 0.5 upgraded cards. |
| **Optimization · Iterations** | It-16 running | It-11 won 15/100 without search and 28/100 with Elite/Boss search. | The blind series ends at It-11. It-12 through It-15 use development seeds. | Measure PPO sample use and win rate in F8. |
| **Stage 3 · Live Desktop Copilot (Deferred)** | **Deferred ⏸** | ⏸ Offline prototype & 120/120 loopback parity archived (live client test deferred) | Read-only C# Mod + Avalonia overlay scaffold (`osx-arm64` / `win-x64` bundles), **0.226 ms** offline CPU inference, **120/120** Python↔C# loopback parity — **not yet run inside the live game client**. | Intentionally deferred until the Optimization track's final 3-Act Combat + Macro + Search stack stabilizes so live Mod integration is done cleanly once. |

### Optimization · Iterations 1–16

**Naming.** The project has two tracks. **Foundation** = Stages 1–6 (each adds a new capability; Stage 3 live copilot is deferred). **Optimization** = numbered Iterations (`Iteration N`, short `It-NN`), each a Diagnose → Fix → Verify loop that never ends. Iterations 1–7 were originally called Stage 7A–7G; code modules and experiment directories keep the old names (`python/sts2_rl/stage7_opt/`, `experiments/stage7g_*`) as history, and new work uses `python/sts2_rl/optim/it08_*` / `experiments/it08_*`.

| Iteration | Former name | Theme |
| --- | --- | --- |
| Iteration 1 (It-01) | Stage 7A | Multi-Act Combat RL |
| Iteration 2 (It-02) | Stage 7B | Multi-Turn Lookahead Search |
| Iteration 3 (It-03) | Stage 7C | `?` Events & Boss Powers |
| Iteration 4 (It-04) | Stage 7D | Deck Discipline & Boss Mastery |
| Iteration 5 (It-05) | Stage 7E | 305 Relics & Strike/Defend Precision |
| Iteration 6 (It-06) | Stage 7F | Loop-Proof Campfire & Max Energy |
| Iteration 7 (It-07) | Stage 7G | Act 2 Boss Readiness & Look-Once Guard |
| Iteration 8 (It-08) | — | Card Value, Relic Audit & Reproducible Search |
| Iteration 9 (It-09) | — | Search Distillation & Combat-First Freeze |
| Iteration 10 (It-10) | — | Deck × Relic Combinations, Act 3 Boss Potential & Oracle Ceiling |
| Iteration 11 (It-11) | — | Macro Search & Run-Value Distillation |
| Iteration 12 (It-12) | — | Potion swaps and card removal |
| Iteration 13 (It-13) | — | Exploration on fixed trajectories |
| Iteration 14 (It-14) | — | Short online KL screen |
| Iteration 15 (It-15) | — | Combat search and potion use |
| Iteration 16 (It-16) | — | F8 arm C · Adaptive PPO learning rate |

### Key Metrics Across Iterations (same 100 locked blind seeds; pure / with the iteration's search)

The Wiki plots the locked series through It-11. The first four are "higher is better" and are measured every iteration; deck size and relic count are analysis metrics only.

| Iteration | Act 1 clear | Act 2 clear | Victories | Avg floor | Deck at run end | Relics at run end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 6 | 70% / — | 5% / — | 0 / — | 25.0 / — | 25.2 / — | 6.0 / — |
| It-01 | 71% / — | 5% / — | 0 / — | 25.4 / — | 25.3 / — | 6.0 / — |
| It-02 | 71% / 75% | 5% / 15% | 0 / 0 | 25.4 / 28.1 | 25.3 / — | 6.0 / — |
| It-03 | 88% / 93% | 17% / 29% | 0 / 2 | 30.8 / 33.6 | 30.6 / 33.0 | 7.7 / 8.3 |
| It-04 | 85% / 91% | 23% / 44% | 0 / 1 | 31.2 / 36.1 | 22.6 / 26.6 | 7.4 / 8.6 |
| It-05 | 72% / 81% | 27% / 47% | 0 / 6 | 29.9 / 35.0 | 22.3 / 23.9 | 7.8 / 9.0 |
| It-06 | 88% / 92% | 35% / 49% | 1 / 3 | 34.2 / 37.5 | 23.6 / 24.8 | 8.9 / 9.7 |
| It-07 | 86% / 90% | 42% / 50% | 5 / 7 | 35.6 / 37.7 | 22.9 / — | 9.1 / — |
| It-08 | 82% / 92% | 44% / 58% | 4 / 8 | 35.1 / 38.8 | 23.7 / 25.7 | 9.3 / 10.3 |
| It-09 | 91% / 97% | 49% / 63% | 5 / 6 | 36.9 / 40.1 | 24.1 / 25.8 | 10.0 / 10.7 |
| It-10 | 91% / 95% | 59% / 65% | 3 / 9 | 38.8 / 40.8 | 25.2 / 25.6 | 10.4 / 11.0 |
| **It-11** | **85% / 88%** | **59% / 72%** | **15 / 28** | **37.5 / 40.1** | 20.9 / 21.6 | 11.3 / 12.4 |

- It-02 only added search, so its pure stack is the It-01 stack. Search arms: time-budgeted act-adaptive search for It-02–It-07, reproducible fixed-simulation Elite/Boss search from It-08.
- Deck and relic counts are taken at run end (death or victory), so they grow with how far a run gets. The It-07/It-08 values were re-measured with the same code (clear rates reproduce run for run); the It-02 and It-07 search arms were not recorded.
- 100-run CIs are about ±10%.

| Iteration | Status | Milestone | Diagnosed Bottleneck → Surgical Fix | Measured Result |
| --- | --- | --- | --- | --- |
| **It-01 · Multi-Act Combat RL** | **Done ✓** | 🏁 **First 3-Act 60-encounter combat model** | Unseen Act 2/3 fights + Ovicopter panic → fixed Rust bridge + Critic Warmup + 356 real harvested Act 2/3 starts. | Single Combat Act 2 **70.0% → 75.0% (+5.0%)**, Act 1 held **89.0%**; exposed deeper power-vocab & deck walls. |
| **It-02 · Multi-Turn Lookahead Search** | **Done ✓** | 🏆 **First full-RL 3-Act Victory (`1/100`) & 3× Act 2 clear** | Single-step intuition misjudged slow Powers & Boss turns → fair `Combat::determinize()` Act-Adaptive search (`52.7 ms` P95). | Single Combat **74.7% → 81.3%** (`Act 3 +10%`); Full Run **tripled Act 2 (5% → 15%)** + first full-RL Victory (`1/100`). |
| **It-03 · `?` Events & Boss Powers** | **Done ✓** | 🏆 **Pure-RL Act 2 `3.4×` (`5%→17%`), w/ It-02 `29%` (`5.8×`) & `2/100` Victories** | 502/502 blind Button-0 `?` event collapse + 64 invisible Boss powers → 103-power Combat v2 + `SemanticThreeActMacroEncoder`. | Full Run Pure **`A1 88% / A2 17%`**; w/ It-02 **`A1 93% / A2 29% / Vic 2%`** (`48.2 ms` P95); cured 100% Button-0 event collapse. |
| **It-04 · Deck Discipline & Boss Mastery** | **Done ✓** | 🏆 **First pure-neural (0-search) 3-Act Victory + `45%` Act 2 (`9×`) & `4/100` Victories** | `0/534` campfire Smiths, `4/100` Shop Removals, `33`-card bloat → `DeckQualityMacroEncoder` (`effective_heal/wasted_heal`) + Boss-focused Combat v3. | Smith **`0% → 37.7%`**, ShopRemove **`4 → 197 (49×)`**, Single Combat **`84.0%`**, Full Run **`A2 45% (9×) / Vic 4%`**. |
| **It-05 · Zero-Blindspot Relics & Strike/Defend Precision** | **Done ✓** | 🏆 **50% Act 2 (`10×`) · 6/100 Victories (95% CI `[+2%, +11%]`!) · 85.0% Single Combat · 0 Unknown Relics** | `diagnose.py` caught `106` unknown Ancient/Boss relics + `199/205` removals deleting `Defend` (0 Strikes!) → 305-relic full vocab + Strike-vs-Defend precision. | Single Combat Pure **`78.0% (+3.3%)`** / Deep **`85.0%`** (`B23 41.7%`); Full Run **`A2 47%–50% (10×) / Vic 6%`** (`47.4 ms`); unknown relics **`106 → 0`**, removals **`184 Strikes / 0 Defends`**! |
| **It-06 · Loop-Proof Campfire & Hooked Max Energy** | **Done ✓** | 🏁 **Campfire reward-hacking loop cured: Act 1 `72% → 88%` (pure), `0` timeouts** | `diagnose.py` caught a `SMITH -> cancel_select` reward-hacking loop (`98.5%` Smith, `13/100` timeouts) + bridge reporting base `max_energy` → shaping only on irreversible state deltas (`-0.08` cancel) + hooked `s.max_energy()`. | Full Run Pure **`A1 88% (+16%, CI [+8%, +25%]) / A2 35% / Vic 1%`**; w/ It-02 Act-Adaptive **`A1 92% / A2 49% / Vic 3%`**; Smith **`98.5% → 39.3%`**; Act 3 entries now show 4/5-energy decks. |
| **It-07 · Act 2 Boss Readiness & Look-Once Guard** | **Done ✓** | 🏁 **Act 2 Boss win `51.5% → 58.3%`, pure Victories `1 → 5`, starter Smiths `29 → 2`** | Act 2 Boss deep-dive: losers enter with less HP / fewer upgrades; starter Smiths always had better options; Boss HP is worthless at A0; greedy `open → cancel` and `select → deselect` loops → win-only Boss reward (Combat v5), Boss-readiness macro shaping, look-once-then-decide mask in training & eval. | Full Run Pure **`A1 86% / A2 42% (+7%) / Vic 5%`** (CI `[0%, +9%]`); It-07 macro on 1000 dev seeds `+1.6%…+5.9%` Act 2 across 3 seeds; rejected: potion rule, cautious-Boss hypothesis. |
| **It-08 · Card Value, Relic Audit & Reproducible Search** | Done ✓ | 🏁 **Blind Act 2 42% → 58%, Victories 5 → 8/100 (reproducible search)** | Causal one-change tests: Kaiser Crab focus is right (forced spread `30% → 9%`); entering the Act 2 Boss, +1 energy is worth `+23%`, +1 potion `+10%`; card value by act × room (Demon Form `+15%` at the Act 2 Boss, `−4…−6%` HP per hallway fight); relic picks are not a bottleneck. Deck-value potential shaping: Act 2 `+4.5%` [+2.1, +7.0] on 2000 fresh runs. Fixed-simulation search: Elite/Boss search Act 2 `+17.2%` on 1000 dev runs. | Learned which cards are worth taking where, and to think a few moves ahead in Elite and Boss fights. |
| **It-09 · Search Distillation & Combat-First Freeze** | **Done ✓** | 🏆 **Pure `91%` Act 1 / `49%` Act 2 / `5` Victories · Search `97%` Act 1 / `63%` Act 2 / Avg Floor `40.07` (new records)** | Combat ceiling (`69.9% → 80.0%`, worlds `K=24` beats depth); Act 3 Boss is deck strength; hard one-hot CE broke `7.5%` of non-overrides → 2 rounds of expert iteration (19,253 perturbed starts + `B=6, K=24, D=18` teacher + Boltzmann/MPO loss `q ∝ p_old · exp(Q/τ)`). | Pure Elite/Boss fights **`69.9% → 74.1%`** (`+10.8%` Act 2 Boss, `+5.0%` Act 3 Boss, Hallway `+0.3%`); frozen `experiments/it09_combat_package/` (`120/120`, `0.144 ms`). |
| **It-10 · Deck × Relic Combinations & Oracle Ceiling** | **Done ✓** | 🏆 **Search `9/100` Victories (record) · Search Act 2 `65%` (record) · Pure Act 2 `59%`** | 1.15M-fight random deck/relic edits on real Boss starts: relics dominate single-item value (Crossbow `+27%`, Demon Form `+15%`); card+card combos `0`, card+relic interactions mostly negative on the logit scale (Strength sources stack sub-additively); Demon Form is worth `+9.3%` Victories when taken in Act 3 but the macro gives it `1%` probability → Act 3 Boss card potential on the frozen It-09 combat. | 2000 fresh runs: Victories `+0.7%` (3-seed mean; frozen seed `+1.9%` [+0.7, +3.1]), Act 2 `+2.9%`. **Clairvoyant search ceiling**: Act 3 Boss only `13.7% → 29.4%` (Act 2 Boss `66% → 83%`): the Act 3 wall is deck building, not combat play. |
| **It-11 · Macro Search & Run-Value Distillation** | **Done ✓** | 🏆 **Pure `15/100` Victories (`5×`, CI `[+4, +20]`) · Search `28/100` Victories · Act 2 `72%` (records)** | Four iterations of diagnose → patch kept pure Victories at `~5%` → learned run value (AUC `0.74`; the PPO critic `0.47`), fair macro rollout search in reseeded futures (`B=3, K=12`, 4 floors, `V` leaves; `+4.05` Victories on 420 dev runs), then 5 rounds of expert iteration (CE to the search pick + KL anchor, `3,000` searched runs per round). | Pure Victories on fresh 3000-run sets `5.6% → 9.8% → 13.0% → 17.1% → 20.4% → 23.5%`, plateau at round 6; Act 1 a few points lower (taking `83%` of Act 1 Elites pays back: banning them costs `−3.9` Victories). |
| **It-12** | Round one evaluated | Potion swaps | Compare the same weights with swaps off and on. | 1,301 → 1,355 wins on 6,000 development seeds. |
| **It-13** | Done | Exploration | Matched-budget replay on 3,000 trajectories. | A 21.70%, B 21.40% on 6,000 dev seeds. |
| **It-14** | Stopped | Online KL screen | One update on 1,530 runs from B. | 3,000 paired development seeds. |
| **It-15** | Evaluated | Combat search | Fixed It-12 macro, It-09 combat. | 140, 182 and 192 wins on 600 paired development seeds. |
| **It-16** | Running | F8 arm C | F7 v3 R363 with adaptive AdamW and 256 decisions per minibatch. | Track coverage, speed and fixed development wins. |

# Player Log: What the AI Learned, Stage by Stage

No AI details here, only what happens at the table. It-11 uses the Ironclad A0 blind panel. The potion experiment uses a separate development panel. "Thinking ahead" means simulating a few turns before playing a card (added in Iteration 2).

| Step | Learned | Bad habit before | Result |
| --- | --- | --- | --- |
| **Stage 1 · Fighting Fundamentals** | Play Bash before Strikes so Vulnerable pays off; decide each turn whether to block or race for lethal; focus one enemy in multi-enemy fights; finish with as much HP as possible. | At first it played cards more or less at random. | Starter deck vs. Act 1 normal fights: 500 of 500 won, losing only 6.2 HP per fight on average. |
| **Stage 2 · Full Card Pool, Relics, Potions, Elites & Bosses** | Combos between Strength, Block, draw and Exhaust; mid-fight card picks (for example which card Armaments upgrades); drinking a potion at the moment it saves the fight. | It only knew the 10 starter cards. | 90.4% win rate with random decks, relics and potions (Elites 92.7%, Bosses 76.7%), including an Elite and a Boss it had never seen. |
| **Stage 4 · First Full Act 1** | HP carries over between fights: lose little in hallway fights and keep potions for Elites and the Boss. | Good single fights, but it burned HP and potions across a whole act. | Act 1 clears 7.1% → 35.7% (map and card picks were still handled by fixed rules). |
| **Stage 5 · Making Its Own Choices Outside Combat** | Skip mediocre cards to keep the deck around 16 cards; read map risk when pathing; weigh Rest against Smith at campfires; buy potions for the Boss at shops. | The fixed rules took almost every card and bloated the deck. | Act 1 clears 35.7% → 77.1%. |
| **Stage 6 · Playing All Three Acts** | Played from floor 1 to the Act 3 Boss without the run ever breaking. | It exposed the big problem: 65% of runs died in Act 2. It had never practised Act 2/3 enemies, and entered Act 2 with only 0.5 upgraded cards out of 20. | Act 1 70% · Act 2 5% · wins 0–1% (100 runs). |
| **Iteration 1 · Learning Act 2 and Act 3 Enemies** | Practised all 60 Act 2/3 encounters, including fight starts taken from real runs. | It had only practised Act 1. Early Act 2/3 practice made it forget Act 1: 0 of 55 Act 2/3 Boss fights won, while Act 1 dropped from 88% to 75%. | Act 2 single-fight win rate 70% → 75% with Act 1 held at 89%. Whole runs barely moved: decks were weak and it still could not read many Act 2/3 powers. |
| **Iteration 2 · Thinking a Few Turns Ahead** | Before playing, it simulates the next few turns using only visible information (no peeking at the draw order). It learned to set up slow Power cards first and to block ahead of a Boss's big turn. Against Insatiable it skipped the Bash its instinct wanted, played Flame Barrier, later found Juggernaut (a card it almost never picks) and won a fight it used to lose. | It only looked at the current move and could not see death coming two turns later. | First full three-act win; Act 2 clears 5% → 15%. |
| **Iteration 3 · Reading ? Events and Boss Powers** | Reads ? events before choosing; recognises 64 Boss and enemy powers it used to be blind to. | It clicked the first option in every ? event (502 out of 502). | Act 2 clears 5% → 17%, or 29% when also thinking ahead. |
| **Iteration 4 · Deck Discipline** | It now Smiths at campfires, removes cards at shops and stops the deck from bloating. | It rested at all 534 campfires and never Smithed, removed a card only 4 times in 100 runs, and grew decks to 33 cards. | Act 2 clears 45% (with thinking ahead); first win without any lookahead. |
| **Iteration 5 · Remove Strikes, Not Defends; Know Every Relic** | Removes Strikes first; recognises all 305 relics, including Ancient and Boss relics. | 199 of 205 removals deleted a Defend and none deleted a Strike; 106 relics were unknown to it. | Removals became 184 Strikes and 0 Defends; Act 2 clears 50% and 6 wins in 100 runs (with thinking ahead). |
| **Iteration 6 · Closing the Campfire Exploit** | Chooses between Rest and Smith based on HP again, and sees its true max energy. | It found that opening Smith and cancelling earned free training reward, so it did that at 98.5% of campfires instead of healing; 13 of 100 runs got stuck. | Act 1 clears 72% → 88%, stuck runs 13 → 0. |
| **Iteration 7 · Preparing for the Act 2 Boss** | Stops upgrading basic Strikes; may look at a card picker and cancel once but not reopen it; understands that HP left after a Boss does not matter (the next Ancient heals to full). | It upgraded basic Strikes 29 times when better cards were available, and reached the Boss with less HP and fewer upgrades. | Act 2 Boss win rate 51.5% → 58.3%; wins without lookahead 1 → 5 in 100 runs. |
| **Iteration 8 · What Cards Are Really Worth; Thinking Ahead in Elite and Boss Fights** | • **Against Kaiser Crab, focusing one claw is right** (forcing spread drops wins from 30% to 9%). • **Before the Act 2 Boss**, one extra energy is worth +23% win rate; one extra potion +10%. • **The same card is worth different amounts in hallway and Boss fights**: Demon Form adds +15% at the Act 2 Boss but costs 4–6% HP per hallway fight, so overall it is about neutral; Offering and Bolas help everywhere. Offering is now taken 51% of the time (was 29%). • **Its relic picks were already good**: forcing any other Ancient option or shop relic never beat its own choice. • **In Elite and Boss fights it simulates a few moves ahead**, lifting the Act 2 clear rate by about 17%. | It took good cards too rarely (Offering, Bolas); search results changed from run to run. | 100 blind runs: Act 2 clear 42% → 58%, Victories 5 → 8 (best so far). The Act 3 Boss is still a wall. |
| **Iteration 9 · Absorbing Search into Instinct (Combat Freeze)** | • **Absorbed search plays directly into fast neural intuition** without slowing down inference: practiced on 19,253 real and perturbed Elite/Boss starts against a 24-world teacher, learning only where lookahead clearly beat intuition while keeping good instincts intact. • **Much sharper Boss fights without thinking ahead**: Act 2 Boss win rate jumped `55.6% → 66.4%` (+10.8%), Act 3 Boss `10.7% → 15.7%` (+5.0%), while Act 2 hallway fights also edged up (`97.0% → 97.3%`). • **Confirmed Act 3 Boss losses are deck-strength limited**: even 11× heavier search only reaches `24.9%` on Act 3 Bosses. | Pure combat still made avoidable Boss mistakes that 1–2 turns of lookahead caught; early hard-label distillation broke 7.5% of already-good moves on near-ties. | 100 blind runs: pure policy jumped to **91% Act 1 / 49% Act 2 / 5 Victories** (avg floor 36.93); with Elite/Boss search reached **97% Act 1 / 63% Act 2 / Avg Floor 40.07** (new records; 6 Victories). |
| **Iteration 10 · What Makes an Act 3 Deck; Taking Demon Form Late** | • **Relics matter far more than single cards** at the Bosses: Crossbow adds `+27%` Act 3 Boss wins, Demon Form `+15%`, most cards `+2…5%`. • **Two cards together are not worth more than apart** (no combo among 18 classic Ironclad pairs); stacking two Strength sources (Demon Form + Brimstone) is worth clearly less than the sum. • **Demon Form should be taken late**: taken in Act 3 it adds `+9.3%` Victories per run, taken in Act 1 it costs Act 2 clears. • **Even an AI that sees the future** (knows every draw and enemy roll) only wins `29%` of Act 3 Boss fights with these decks (`83%` at the Act 2 Boss). | It gave Demon Form about 1% probability whenever offered and never took it; the Act 3 decks simply cannot beat the Act 3 Bosses, however well they are played. | 100 blind runs: with Elite/Boss thinking ahead **9 Victories** (best so far) and Act 2 `65%`; without lookahead Act 2 `59%`, Victories `3` (100 runs are too few to separate this from It-09).|
| **Iteration 11 · Learning by Trying Out Futures** | • **Before each uncertain choice outside combat** (which card, which path, shop, rest, Ancient), it now tries its top 2–3 options in 12 freshly re-dealt futures (it never sees the real one), plays 4 floors ahead and judges where it stands. Then it practises copying those judgements until it plays that way without the lookahead. • **It takes Elites much more often** in Act 1 (83% of offered Elites, was 41%). It dies a bit more in Act 1, but the extra relics win more games later: forcing it to skip Act 1 Elites costs about 4 wins per 100 runs. • **Smaller decks, more relics**: about 21 cards (was 25) and one more relic at run end. • **Healing at high HP before the Boss is fine**: forcing Smith there made it worse. | It built decks that could not beat the Act 3 Bosses and won about 5 runs in 100 no matter what was patched. | 100 blind runs: **15 wins without any lookahead** (was 3), **28 wins with Elite/Boss thinking ahead** (was 9), Act 2 72% (best so far). |

### It-12 · Potion swaps and card removal

A full belt now allows a potion swap. At removal screens three copies of Strike can crowd Defend out of search. A separate 6,000-game test changed only the first eligible Act 1 removal to Defend. It flipped 323 losses to wins and 275 wins to losses. That does not justify always removing Defend first.

**It-11 on the blind panel** wins `15/100` blind runs on instinct alone and `28/100` when it thinks ahead in Elite/Boss fights; reaches Act 3 in `59–72%` of runs; plays Act 1 aggressively (takes most Elites for relics), keeps decks around 21 cards, removes Strikes, keeps potions for Bosses. Remaining bottleneck: **Act 3 Bosses** still cause over a third of deaths (the Boss is left at about half HP), and the lookahead over macro choices still finds about 6 more wins per 100 that the fast policy has not absorbed.

### Parallel Research Track

The [end-to-end training log](tutorial-rl-from-scratch.html#view-transformer) separates A–E imitation experiments from F’s random initialization. F5 won 2,289 of 10,240 training games in R861–880 (22.35%).

**[F8 · Adaptive PPO, arm C](tutorial-rl-from-scratch.html#en-s16-intro)** continues F7 v3 R363. See Iteration 16 for the controller and first measurements.

**[F6 · Visible state and identity](../experiments/terminal_10m/f6.md)**

F6 starts from F5 R1800 with fresh AdamW state, seeds and round numbering. It keeps dynamic previews, card IDs, upgrade flags, five-head PPO and rewards. It adds enemy kind IDs, combat-local card identities, a shared Strike tag and visible relic counters and status. Initial wins matched F5 on all 60 dev seeds (29 wins). The previous F6–F10 series is deprecated.

**2026-12-18 · [Combat history experiment](../experiments/terminal_10m/f5_history.md)**

F5-history starts from R1757 and adds the last 32 combat decisions and four counters. The five value heads still estimate discounted milestone returns. The optional effect head predicts enemy HP loss, changes in block and energy, draws and kills. Combat exits without a final snapshot are excluded from supervision. One CPU update per variant covered 811 decisions with previews and 824 with previews masked. The masked run with auxiliary weight 0.1 used 337 labels. These checks leave win rates open.

---

## Stage 1 Overview: Training Data & Modeling Stack

### 1. Where Does the Training Data Come From? (No Offline Dataset)
- **On-Policy Self-Play**: RL does not train on a pre-recorded CSV. Starting from random weights, 8 parallel worker processes play live combats against the simulator, generating `(state, candidates, action, reward)` trajectories. Once 2,048 steps accumulate, we run one PPO update and **discard the old trajectories immediately**.
- **Cards, Relics & HP**: Generated directly by `sts2-core` (`CombatConfig::new(Character::Ironclad, seed, 0)`): fixed 10 starter cards (`5× StrikeIronclad`, `4× DefendIronclad`, `1× Bash`), fixed starter relic `BurningBlood`, fixed `80 HP / 3 Energy`, plus enemy-injected `Slimed` / `Dazed` status cards.
- **Per-Episode Variance**: Every `reset()` samples a `(seed, encounter)` pair; the engine rolls enemy HP, shuffles the draw pile, draws 5 cards, and rolls initial intents.
- **Disjoint Splits & Honest Scope**: Training uses 13 Act 1 Overgrowth normal encounters (`seed ∈ [10000, 1000000)`), alongside locked disjoint `dev` (200), `test` (500), and 3 held-out `unseen_encounters` (300). Stage 1 focuses strictly on starter-deck tactical rhythm; full card pools, relics, potions, and choices move to Stage 2.

### 2. Modeling & Algorithm Stack
- **Masked POMDP**: Piles are encoded strictly as unordered multisets; monster names/IDs are intentionally omitted to force mechanical generalization. Dynamic legal actions use `MAX_ACTIONS = 64` with strict boolean masking (overflow raises an error — never silently truncates). Natural `terminated` outcomes are strictly separated from step-cap `truncated` endings.
- **Architecture (`CandidateActorCritic`)**: ~50K-param MLP — 128-dim state encoder, state-only value head $V(s)$, and a weight-shared candidate scorer applying `-1e9` masking before softmax.
- **3-Step Progressive RL Stack**: Hand-written **REINFORCE** on 1 encounter (with 5 mathematical mask/gradient checks) → **SB3 `MaskablePPO`** reference → custom 8-worker **PyTorch PPO + GAE** (truncation value bootstrapping, clipped value loss, linear entropy annealing, KL early stopping).
- **Reward Ablation & Rigorous Eval**: Sparse win/loss (`+1/-1`) vs HP-loss penalty (`1 - 0.8·hp_loss/80`), 3 random seeds, `dev`-only model selection, 500-fight paired bootstrap 95% CIs, and manual turn-by-turn replay audits.
- **ONNX Packaging**: Standard bundle (`model.onnx`, `manifest.json`, `test_cases.json`, SHA-256) verified across 120 live snapshots.

---

## 0. Simulator Interface & Environment Setup

### 0.1 Synchronous Combat Wrapper

Assume a deterministic combat bridge [`python/combat.py`](../python/combat.py) with two core calls:

```python
from combat import Combat

with Combat() as env:
    state = env.reset(seed=2009, encounter="OVERGROWTH_CRAWLERS")
    next_state = env.step(0)  # index into state["actions"]
```

Each `reset` / `step` returns a JSON **snapshot**:

```json
{
  "protocol_version": "combat-v1",
  "game_version": "sts2-0.111.0",
  "snapshot_id": 0,
  "encounter": "OVERGROWTH_CRAWLERS",
  "status": "play",
  "round": 1,
  "energy": 3,
  "max_energy": 3,
  "player": {"id": 0, "hp": 80, "max_hp": 80, "block": 0, "powers": []},
  "enemies": [
    {
      "id": 1, "kind": "Shrinker Beetle", "hp": 40, "max_hp": 40, "block": 0,
      "powers": [], "intents": [{"kind": "Debuff", "attack": null}]
    }
  ],
  "hand": [
    {"id": 10, "kind": "StrikeIronclad", "card_type": "Attack", "cost": 1, "upgraded": 0}
  ],
  "relics": ["BurningBlood"],
  "draw_count": 5, "discard_count": 0, "exhaust_count": 0,
  "draw_pile": ["Bash", "DefendIronclad", "DefendIronclad", "StrikeIronclad", "StrikeIronclad"],
  "discard_pile": [], "exhaust_pile": [],
  "actions": [
    {"type": "play", "slot": 0, "card_id": 10, "target": 1},
    {"type": "end"}
  ]
}
```

### 0.2 Python Environment

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy torch gymnasium sb3-contrib stable-baselines3 onnx onnxscript onnxruntime scipy
```

---

## 1. Modeling Card Combat as a Masked POMDP

1. **Zero Hidden-Information Leakage**: [`contracts/combat_protocol.json`](../contracts/combat_protocol.json) and [`python/sts2_rl/protocol.py`](../python/sts2_rl/protocol.py) expose piles only as sorted multisets and intentionally omit monster names, encounter IDs, RNG seeds, and hidden intents — preventing memorization and guaranteeing live-client transfer.
2. **Dynamic Action Space + Strict Masking**: Fixed ceiling `MAX_ACTIONS = 64` with boolean `action_mask`. [`validate_snapshot()`](../python/sts2_rl/protocol.py) throws immediately on non-terminal empty action lists, unknown action types, or `len(actions) > 64` (never silently truncates).
3. **`terminated` vs `truncated`**: Natural end (`won`/`lost`) bootstraps `0.0`; artificial step cap (`max_steps=200`) preserves `terminal_obs` before auto-reset and bootstraps $V(s_T)$ in GAE.

---

## 2. Feature Engineering (`python/sts2_rl/encoder.py`)

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `state_vec` | `(248,)` | `float32` | Global combat summary (14 scalars, 15 player powers, 2 relics, 3×9 pile multisets, 5×38 enemy slots) |
| `action_feats` | `(64, 49)` | `float32` | Per-candidate card/target semantics (`est_damage`, `est_hp_damage`, `is_lethal`, `useful_block`, `applies_vulnerable`, target powers) |
| `action_mask` | `(64,)` | `bool` | Legal candidate slots |

Every feature is pure arithmetic driven solely by `contracts/combat_protocol.json` so Python and C# stay bit-compatible.

---

## 3. Baselines, Disjoint Seeds & Deterministic Replay (M1)

Locked disjoint splits in [`contracts/seeds.json`](../contracts/seeds.json): `train` (`10000..999999`), `sanity_small` (`500..599`), `dev` (`1000..1199`), `test` (`2000..2499`), `unseen_encounters` (`3000..3299`).

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.run_m1
PYTHONPATH=python .venv/bin/python -m sts2_rl.replay experiments/m1_baselines/heuristic_lethal_defend_test.json --index 0 --verbose
```

| Split | Policy | Win Rate | Avg HP Loss (Wins) | Avg Decisions |
| --- | --- | ---: | ---: | ---: |
| `sanity_small` (100) | Random Legal / Heuristic | 22.0% / 84.0% | 55.77 / 51.43 | 20.9 / 34.2 |
| `dev` (200) | Random Legal / Heuristic | 42.0% / 69.0% | 40.46 / 26.06 | 23.0 / 33.0 |
| `test` (500) | Random Legal / Heuristic | 48.0% / **70.0%** | 41.83 / **25.33** | 22.9 / 32.8 |
| `unseen_encounters` (300) | Random Legal / Heuristic | 42.3% / **62.7%** | 35.52 / **27.96** | 22.3 / 31.4 |

---

## 4. Candidate-Scoring Architecture (`python/sts2_rl/model.py`)

Fixed action heads break whenever hand/target ordering changes. `CandidateActorCritic` encodes state once, scores every candidate with shared weights (permutation equivariance), keeps the value head strictly state-only, uses orthogonal initialization (`gain=0.01` on the final scorer layer), and masks padded slots with `-1e9` before softmax:

```python
def forward(self, state_vec, action_feats, action_mask):
    state_emb = self.state_encoder(state_vec)              # (B, 128)
    value = self.value_head(state_emb).squeeze(-1)         # (B,) state-only critic
    act_emb = self.action_encoder(action_feats)            # (B, 64, 64)
    state_exp = state_emb.unsqueeze(1).expand(-1, action_feats.shape[1], -1)
    raw_logits = self.scorer(torch.cat([state_exp, act_emb], dim=-1)).squeeze(-1)
    masked_logits = torch.where(
        action_mask.to(dtype=torch.bool), raw_logits, torch.full_like(raw_logits, -1e9)
    )
    return masked_logits, value
```

---

## 5. REINFORCE Sanity Check & 5 Mathematical Invariants

Before writing PPO, [`train_reinforce.py`](../python/sts2_rl/train_reinforce.py) verifies 5 invariants (`probs[~mask] == 0`, padded-slot mutation invariance `0.0`, zero gradient into padded slots, zero policy-loss gradient into `value_head`, and exact SGD sign check on `+1/-1` returns). In 800 episodes (~10s on `CUBEX_CONSTRUCT_NORMAL`), REINFORCE reaches **100.0% win rate (`20.12` HP loss)** vs Heuristic **84.0% (`51.43` HP loss)**.

---

## 6. SB3 `MaskablePPO` Reference (and a Real Threading Bug)

[`train_sb3.py`](../python/sts2_rl/train_sb3.py) trained 250K steps in 48s (`5,207` SPS): `dev 99.0%`, `test 99.8%` (`28.07` HP loss), `unseen 100.0%`.
- **Real Bug Caught**: Running 4-thread evaluation raised `ValueError: illegal action` because SB3 stores `self.policy.action_dist` as mutable state on the policy object. Adding a `threading.Lock()` fixed it — and highlighted why our stateless custom `CandidateActorCritic` is naturally thread-safe.

---

## 7. Custom PyTorch PPO + GAE (`python/sts2_rl/train_ppo.py`)

8 parallel Rust `combat-bridge` workers (`4,000–5,500` SPS on Apple M4 Max), `num_steps=256` (`batch_size=2,048`, 8 minibatches × 4 epochs), proper truncation bootstrapping in GAE, clipped value loss, linear entropy annealing (`0.015 → 0.003`), and KL early stopping (`1.5 * target_kl`):

```python
for t in reversed(range(cfg.num_steps)):
    next_val_raw = next_value if t == cfg.num_steps - 1 else values_buf[t + 1]
    done = terminateds_buf[t] | truncateds_buf[t]
    next_nonterminal = (~done).astype(np.float32)
    bootstrap_val = np.where(
        truncateds_buf[t],
        trunc_bootstrap_buf[t],
        np.where(terminateds_buf[t], 0.0, next_val_raw),
    )
    delta = rewards_buf[t] + cfg.gamma * bootstrap_val - values_buf[t]
    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
    advantages[t] = last_gae
returns = advantages + values_buf
```

---

## 8. HP-Penalty Ablation, Replay Audit & ONNX Export (Stage 1)

Once `sparse` PPO saturates at 100% win rate, every win yields `+1.0` regardless of remaining HP. Adding a safe linear HP penalty on wins:

$$R_{\text{win}} = 1.0 - \alpha \cdot \frac{\text{hp\_loss}}{\text{max\_hp}}, \qquad \alpha = 0.8$$

Even a 1-HP win (`+0.21`) strictly beats losing (`-1.0`) by `+1.21`, while $\gamma = 0.99 < 1$ prevents stalling. Across 3 seeds on 500 blind test fights ([`experiments/m2_summary.md`](../experiments/m2_summary.md)):
- `PPO sparse` (3-seed mean): **100.0% win**, `22.29` HP loss (`ev ~ 0.55`).
- `PPO hp_penalty` (3-seed mean): **100.0% win**, **`19.43` HP loss** (`-2.40` to `-3.42` paired HP saved vs `sparse`; `-8.35` to `-9.81` vs Heuristic; `ev ~ 0.85`), **100.0% unseen win rate**.
- **Replay audit (`OVERGROWTH_CRAWLERS`, seed `2009`)**: Heuristic stalls defending Turn 1 and dies Turn 9 under `Shrink`; PPO tanks 4 chip damage (healed by `BurningBlood`) to kill `Shrinker Beetle` by Turn 3 and finishes `58/80 HP` on Turn 6.
- **ONNX Export ([`experiments/model_package/`](../experiments/model_package/manifest.json))**: `120/120` Top-3 exact parity (`max_prob_diff = 5.07e-7`), CPU latency **P50 `0.046 ms` / P95 `0.072 ms`**.

---

# Stage 2 · Complex Combat (Full Pool, Relics, Potions, Choices, Elites & Bosses)

## Stage 2 Overview
- **Training Data ([`sample_act1_loadout`](../python/sts2_rl/stage2/protocol.py))**: On-policy rollouts across all **85 single-player Ironclad cards** (+ upgrades & status/curse cards), **126 relics**, **48 potions**, mid-combat `Status::Decision` choice prompts, chipped-HP starts, and all **22 Act 1 Overgrowth encounters** (17 train + 5 held-out unseen including `BYRDONIS_ELITE` and `VANTOM_BOSS`).
- **Engine & Architecture**: Replaced hardcoded card tables with live Rust `CombatState::card_preview`, unified all 5 action types (`play`, `potion`, `end`, `choose_pick`, `choose_done`) into 64 masked slots, and upgraded to [`SetCandidateActorCritic`](../python/sts2_rl/stage2/model.py) (**344K params**: shared Card/Relic/Potion Embeddings + DeepSets pooling + Bag-of-Embeddings piles + 2-head masked Enemy Self-Attention + Cross-Candidate Context).
- **6 Invariant Checks**: Zero invalid-slot probability, zero padded-slot mutation leakage, exact `0.0` value delta when reversing hand/relic order (strict DeepSets permutation invariance), zero invalid-slot gradients, and isolated value head.

## Stage 2 Loss, Update Loop & Results (`600K` steps, `γ = 0.995`)

$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{clip}}(\theta) + 0.5\,\mathcal{L}_{\text{VF}}(\theta) - c_{\text{ent}}(t)\,\mathcal{H}(\pi_\theta)$$

- **500-Fight Blind Test + 300 Unseen ([`experiments/stage2_summary.md`](../experiments/stage2_summary.md))**:
  - `Stage2 Heuristic`: `69.2%` overall (`89.5%` Normal / `68.7%` Elite / `42.7%` Boss) | Unseen `82.3%` (`BYRDONIS 70.0%` / `VANTOM 56.7%`)
  - **`Stage2 PPO hp_penalty (s=2)`**: **`90.4%`** overall (`99.0%` Normal / **`92.7%`** Elite / **`76.7%`** Boss, **`+21.2%` CI `[+17.6%, +25.0%]`**) | Unseen `93.3%` (**`BYRDONIS 98.3%`** / `VANTOM 68.3%`)
  - `Stage2 PPO sparse (s=0, dev best)`: `88.2%` test | Unseen **`93.7%`** (**`VANTOM 75.0%`**)
- **Boss Replay (`THE_KIN_BOSS`, seed `20365`, 62/80 start)**: PPO plays 0-cost `PrimalForce+` → 3× `GiantRock+` burst → `FirePotion` → `LiquidMemories` at 0 energy to fetch a 4th `GiantRock+` → `Armaments` upgrades `StoneArmor` → `PaperPhrog` 42-dmg lethal finish at `52/80 HP` (losing only 10 HP).
- **ONNX Package ([`experiments/stage2_model_package/`](../experiments/stage2_model_package/manifest.json))**: `120/120` Top-3 exact parity (`max_prob_diff = 4.77e-7`), CPU **P50 `0.153 ms` / P95 `0.214 ms`**.

---

# RL Engineering Playbook: Hyperparams, Debugging, Splits & Online Inference

1. **Hyperparameter Defaults**: `batch_size = 8 × 256 = 2,048` (`minibatch = 256`), Adam `lr = 3e-4 → 2e-5` (`eps = 1e-5`), `gamma = 0.99` (short) / `0.995` (Boss/full-run), `gae_lambda = 0.95`, `clip_coef = 0.2`, `vf_coef = 0.5`, `ent_coef = 0.02 → 0.004`, `hp_penalty_coef = 0.35–0.80`. Priority order: masks/gradients → reward sanity → truncation bootstrapping → LR/entropy → architecture.
2. **Debugging Checklist**: Ignore raw `pg_loss` magnitude; watch `dev` win rate, `explained_var`, `approx_kl` (`0.0005–0.02`), and `entropy`. Real bugs solved include Stage 1 `ev` drop at 100% win saturation, SB3 `predict` thread-safety crash, and Iteration 1's `Ovicopter` terminal intent panic & v1 catastrophic forgetting.
3. **Seed Hygiene**: Disjoint `train` / `dev` / `test` / `unseen_encounters` splits with frozen loadouts on `test` for paired bootstrap CIs.
4. **Online Inference Optimization**: Strip PyTorch/GPU via ONNX, pin single-threaded CPU ORT (`intra_op=1, inter_op=1`), run 10 warmup passes, enforce `snapshot_id` staleness clearing & fail-safe pauses on overflow/unknown versions, and gate every release with 120-snapshot parity checks.
5. **Dual-Brain Architecture, Relic Learning & Explainable Coaching**: Ship just 2 ONNX models (Combat + Macro) plus a zero-weight search wrapper (`InfosetSearchPolicy` — Fast / Deep / Elite+Boss / Act-Adaptive are runtime flags on the same weights, never separate checkpoints). Keep strict separation of concerns during capability building (no leaky map topology inside Combat so debugging stays instant; avoids 400-step credit-assignment collapse of from-scratch unified merging). Relics are learned via shared `nn.Embedding(305, 24)` + DeepSets pooling + causal counterfactual trial-and-error (augmented with explicit semantic tags like `+1 Max Energy` for rare relics). For future in-game coaching explainability, pair grounded evidence from It-02 counterfactual rollouts + 0.15 ms leave-one-out macro feature attribution with an LLM narrator (never letting the LLM compute plays itself).


## Performance Log: Simulation Throughput (Iteration 11 tooling)

Record what one update produces. F5 updates a shared policy on 512 games. It-12 searches 3,000 games before distilling one macro policy. Track simulation counts, elapsed training time and independent evaluation results separately.

Training updates take minutes; what is slow is **simulation**: evaluation, search-data generation and macro search (It-11 search costs `~35 s` per run, `~70×` a pure run; one search dataset took `~3 h`). Every optimization below is gated by **bit-exact parity**: same decisions, same Q values, same run outcomes as the old path.

### 1. Where a decision step's time goes (profiled before any change)
Recorded 4,274 engine requests from 10 pure runs and replayed them alone; profiled Python with `cProfile` and the bridge with macOS `sample`.

| Part of one combat step | Time | Share |
| --- | ---: | ---: |
| Game rules (Rust engine) | ~10–15 µs | **< 5%** |
| Rust builds + serializes the JSON observation (~5.5 KB) | ~70 µs | ~13% |
| Pipe round trip + process wake-ups | ~100 µs | ~18% |
| Python `json.loads` | ~50 µs | ~9% |
| Python feature encoder | ~150–180 µs | ~30% |
| ONNX Runtime, one sample | ~140 µs | ~25% |

- **"Rewrite Python in Rust?"** The engine already is Rust and its rules are `< 5%` of the step. The cost is the glue: JSON, IPC, Python encoding and one-sample inference.
- ONNX batching: combat model `140 µs` at batch 1 → `62 µs/sample` at batch 24; macro `93 → 43 µs/sample`.
- Tried and dropped: writing each response with a single `write_all` instead of `println!` (no change, byte-identical output).

### 2. Step 1 — lockstep batched rollouts (`runs_fork` / `runs_step`)
- A searched macro decision runs top-B × K = `3 × 8 = 24` rollouts. They used to run one after another (one engine request and one ONNX call per step each). Now all 24 advance together: the bridge copies the saved run into 24 branches (`runs_fork`) and steps them all in one request (`runs_step`, with optional reseed per branch); Python makes one combat and one macro ONNX call per step.
- Each branch keeps its own macro guard / heuristic state (exactly what `reset_episode()` gave each sequential rollout).
- **Parity**: 169/169 searched decisions identical, Q values equal to the last bit, same run outcomes, on both machines. `--sequential` keeps the old path.
- **Speed**: search time `×1.35` on an idle M5 Pro, `×1.8` on the fully loaded M4 Max.

### 3. Step 2 — combat features encoded in Rust (`src/features.rs`)
- After batching, ONNX was nearly free; JSON + the Python encoder were most of the time. The bridge now encodes the combat inputs itself: a line-by-line Rust port of `Stage2Encoder` (+ the conserve-potions mask) applied to the same observation, with numpy-2 rounding (f64 math rounded once to f32; `+=` into float32 arrays adds in f32, NEP 50).
- `runs_step` fast mode returns `{phase: "combat", fast: row, n_actions}` for encodable combat states and appends the packed little-endian rows after the JSON line; Python views them with a numpy structured dtype (row size checked against the engine at start-up). Macro decisions and non-encodable states still get full JSON.
- **Parity gate** ([`perf/feature_parity.py`](../python/sts2_rl/perf/feature_parity.py)): whole runs with ε-random combat actions (ε = 0.15 and 0.4), every model input compared bit for bit: **71,263 combat states, 0 mismatches**. Search on 3 seeds: same 169 decisions, Q values and outcomes.
- **Speed** (M5 Pro, search time for 3 runs): sequential `29.1 s` → batched JSON `21.5 s` → **batched Rust features `13.7 s` (×2.13)**.

### 4. Step 3 — two machines (`--shard` / `--merge`)
- Runs are independent per seed, so `it11_macro_search --shard i/k` plays seeds `i, i+k, …` and `--merge` rebuilds the paired report; a 24-run pure + search eval split across the M4 Max and an M5 Pro (18 cores, 48 GB) merged to exactly the unsharded result. The second machine runs the same arm64 binary and venv copied to the same paths (no install); host addresses stay out of git.

### 5. What is left
- The bridge is now mostly idle (waiting on Python). Remaining cost: the Python macro encoder (~20% of search time), JSON for macro branches, piping `22.9 KB` mostly-zero feature rows, and Python loop overhead. Next candidates: send only the used action rows (or shared memory), and port the macro encoder the same way.

---

# Stage 3 · Live Companion (Read-Only C# Mod + Cross-Platform Avalonia Overlay)

- **Read-Only Mod ([`mod/STS2ReadOnlyExporter/`](../mod/STS2ReadOnlyExporter/))**: Reads visible state at stable decision points via `ICombatReflectionAdapter`, sorts pile multisets alphabetically to prevent draw-order leaks, streams over non-blocking `Loopback NDJSON` (`127.0.0.1:47221`), sends `{"event":"clear"}` on player actions/disconnects, and pauses automatically on version mismatch (`!= sts2-0.111.0`), multiplayer, or `> 64` actions.
- **C# Encoder & CPU ONNX ([`desktop/STS2Companion.Core/`](../desktop/STS2Companion.Core/))**: 1:1 mirror of all 13 Python tensors (`Stage2Encoder.cs`), SHA-256 verification before loading `model.onnx`, single-threaded `Microsoft.ML.OnnxRuntime 1.32.0` + 10 warmup runs, Top-3 **Policy Preference** display (never mislabeled as win rate) with `Near-Tie` flagging (`< 0.1%`).
- **Debugging Note**: Upgraded ORT `1.21.0 → 1.32.0` + explicit `using var opts = new SessionOptions()` to eliminate a macOS arm64 shutdown mutex crash (`exit 134`) and cut ORT CPU P95 from `0.213 ms` to `0.142 ms`.
- **120-Snapshot Python ↔ C# Parity ([`experiments/stage3_parity/summary.md`](../experiments/stage3_parity/summary.md))**: Max float32 tensor diff **`2.980e-8`** (1 ULP), `0` ID/mask mismatches, **120/120 (100.0%) Top-1 & Top-3 parity**, warmed E2E latency **P50 `0.197 ms` / P95 `0.226 ms`** (`660×` faster than the 150 ms budget), standalone `osx-arm64` & `win-x64` bundles, and full disconnect/reconnect loopback E2E test passed (see [`mod/README.md`](../mod/README.md)).

---

# Stage 4 · Act 1 Full-Run Closed Loop & Cross-Combat Bridge

- **Full-Run Engine Bridge**: Extended `src/main.rs` and `python/combat.py` to `sts2-core::run::Run` (all 17 Act 1 floors: Neow, visible map + 4-floor lookahead, combats, rewards, campfires, chests, shops, events) with `Run::accepts()` pre-validation (`0%` crashes/truncations).
- **Fixed Rule Macro ([`macro_heuristic.py`](../python/sts2_rl/stage4/macro_heuristic.py))**: Held constant across 140 blind seeds ([`contracts/stage4_seeds.json`](../contracts/stage4_seeds.json)) to isolate combat policy gains (`HEAL` below 60%/75% HP else `SMITH`, health/gold-aware map scoring, static `CARD_TIERS` drafting, shop strike-removal/relics/potions, fallback event choice).
- **140-Seed 6-Arm Ablation ([`experiments/stage4_fullrun/summary.md`](../experiments/stage4_fullrun/summary.md))**:
  - `Random Combat`: `0.0%` | `Heuristic Combat`: `7.1%` | `Stage2 PPO sparse`: `19.3%`
  - `Stage2 PPO sparse + Potion Conservation`: `25.7%` | `Stage2 PPO hp_penalty (s2)`: `25.7%`
  - **`Stage2 PPO hp_penalty (s2) + Potion Conservation`**: **`35.7%`** (`50/140`, `+28.6%` vs Heuristic, `+16.4%` vs naive `sparse` PPO, Boss reach `70.7%`, Boss win rate `50.5%`, exported to [`experiments/stage4_combat_package/`](../experiments/stage4_combat_package/) at `0.210 ms` P95).

---

# Stage 5 · Macro Decision RL (Act 1 Clear: 35.7% → 77.1%)

- **Hierarchical Environment ([`python/sts2_rl/stage5/run_env.py`](../python/sts2_rl/stage5/run_env.py))**: 8 parallel full-run workers backed by the frozen Stage 4 Champion Combat ONNX (`~550` macro decisions/sec).
- **Network ([`python/sts2_rl/stage5/model.py`](../python/sts2_rl/stage5/model.py))**: `MacroCandidateActorCritic` (`195,618` params) — Card/Relic/Potion embeddings, DeepSets relic/potion pooling, 135-dim run summary (including visible Act Boss one-hot & deck composition), and Cross-Candidate Context; passed all 6 invariance checks.
- **Progressive Tiers + BC vs Scratch PPO Ablation (140 blind seeds, [`experiments/stage5_macro/summary.md`](../experiments/stage5_macro/summary.md))**:
  - Stage 4 Heuristic Macro: `35.7%` → Tier 1 (`rewards` BC+PPO): `36.4%` → Tier 2 (`+map/rest` BC+PPO): `41.4%` → Tier 3 Full Macro (`BC+PPO s0/s1`): `63.6% / 68.6%`
  - **Tier 3 Full Macro (`Scratch PPO`)**: **`77.1%`** (`108/140`, **`+41.4%` CI `[+31.4%, +51.4%]`**, avg floor `16.69`, Boss reach `93.6%`, Boss win rate `82.4%`, unseen `VANTOM_BOSS` win rate **`88.4%`**).
- **Behavioral Audit & BC Warm-Start Lesson**: Pure Scratch PPO beat BC+PPO (and avoided a `SMITH ↔ CancelSelect` loop seen in BC+PPO s1) because smooth floor-progress shaping let Scratch PPO discover aggressive shop potion stocking (`6 → 68`, `11×`, entering Boss at `76.0 HP + 2.11` potions) and lean ~16-card decks without heuristic bias. Exported to [`experiments/stage5_macro_package/`](../experiments/stage5_macro_package/) (`784 KB`, `120/120` Top-3 parity, `0.124 ms` P95).
- **Honest Capability Boundaries**: `?` Events are not yet semantically encoded (index-only statistical avoidance); no multi-turn combat lookahead yet; macro trained only for Act 1; live Avalonia overlay currently serves combat ONNX only.

---

# Stage 6 · Full 3-Act End-to-End Pipeline & Baseline (Act 1 → 2 → 3)

- **Connectivity ([`contracts/stage6_3act_seeds.json`](../contracts/stage6_3act_seeds.json) + [`python/sts2_rl/stage6/`](../python/sts2_rl/stage6/))**: Verified all 51 floors (`Overgrowth → Hive → Glory → The Architect Victory`) with **0.0% crashes, 0.0% stops, 0.0% truncations** (`100` blind runs in `2.6s`) and exported `906 KB` 3-Act Macro ONNX ([`experiments/stage6_3act_package/`](../experiments/stage6_3act_package/)).
- **100-Seed Blind 3-Act Baseline Funnel ([`experiments/stage6_3act/summary.md`](../experiments/stage6_3act/summary.md))**:
  - `Stage4 Combat + Heuristic Macro`: Act 1 `33%` → Act 2 `1%` → **3-Act Victory `1%`** (avg floor `18.59`, Deaths `67/32/0`)
  - `Stage4 Combat + Stage5 Act1 Macro`: Act 1 `69%` → Act 2 **`6%`** → **3-Act Victory `0%`** (avg floor `24.79`, Deaths `31/63/6`)
  - `Stage 6 3-Act Macro RL (s1, 240K)`: Act 1 **`70%`** → Act 2 `5%` → **3-Act Victory `0%`** (avg floor **`25.03`**, Deaths **`30/65/5`**)
- **Act 2 Death Audit**: 93% of Act 2 entries died in Hive, pinpointing two bottlenecks: unseen Act 2/3 encounters (`THE_INSATIABLE_BOSS`, `BOWLBUGS_NORMAL`, `KAISER_CRAB_BOSS`, `ENTOMANCER_ELITE`) and weak decks entering Act 2 (avg `20.0` cards with only `0.5` upgrades and `4.3` Strikes).

---

# Iteration 1 · Multi-Act Combat RL Fine-Tuning & Debugging Diary

## 1. Data & Anti-Forgetting Recipe
- **Data ([`train_7a_combat.py`](../python/sts2_rl/stage7_opt/train_7a_combat.py))**: Extended `src/main.rs` to expose all 80 encounters in `ALL_ACTS`; It-01 trains across all 60 encounters on the 3-Act path (Overgrowth 22 + Hive 20 + Glory 18), mixing **356 real Act 2/3 combat starts harvested from disjoint 3-Act runs** (20%) with 4 coherent Ironclad scaling archetypes (80%, including a 28% Act 1 anchor).
- **Anti-Forgetting Fine-Tuning**: Zero-change warm-start from `stage2_ppo_hp_penalty/seed_2/best.pt` (344K params, 100% drop-in compatible with Stage 3 C# Overlay) + **12-update Critic-Only Warmup** + low LR (`7e-5 → 1e-5`) & low entropy (`0.005 → 0.001`) + tight KL (`0.015`) + **bounded loss damage-progress shaping** (`-1.0 + 0.30 × enemy_hp_dealt_frac ∈ [-1.0, -0.70]`, strictly below win rewards `[+0.65, +1.0]`).

## 2. Step-by-Step Metrics Waterfall (4 Real Training Pitfalls Solved)

| Iteration / Fix | Key Metric | Before | After | Net Gain (Δ) |
| --- | --- | ---: | ---: | ---: |
| **Step 1 · Pitfall #1**: Rust terminal `Ovicopter` intent panic | 60-encounter stress test / throughput | Crash at 17s (0 steps) | **1,200 fights · 0 panics** | **Unblocked (~780 sps)** |
| **Step 2 · Pitfall #2**: 0% Boss dead-zone + forgetting → v2 | 240-fight Dev (Act 1 / Act 2 Hive) | A1 75.0% · A2 49.0% | **A1 91.7% · A2 71.0%** | **A1 +16.7% · A2 +22.0%** |
| **Step 3 · Pitfall #3**: Filter event-only monster crash | Real Act 2/3 combat harvest pool | Crash at 31s | **356 clean states** | **Usability 0% → 100%** |
| **Step 4 · Final It-01 Eval**: 300 blind fights vs 100 3-Act runs | Standalone Hive / 3-Act Act 2 clear | 70.0% / 5% | **75.0% / 5%–8%** | **Combat +5.0% · Run +0%~3%** |

1. **Rust Terminal Intent Panic (`a creature is added outside of combat`)**: After player death set `s.in_progress = false`, `observe_combat()` still called `s.intents(id)` on surviving `OVICOPTER_NORMAL`, dry-running `add_created_enemy()`. Guarded `intents()` and `card_preview()` on `s.in_progress` (`5cbdcae`); 1,200-fight stress test passed with `0` panics.
2. **v1 Catastrophic Forgetting**: Unsynergized random Act 2/3 decks went `0/55 (0.0%)` on Hive/Glory Bosses, while un-warmed critic TD shocks (`-1.7`) + high entropy (`0.015`) crashed Act 1 from `88.3%` to `75.0%`. Fixed with realistic archetype loadouts + 12-update Critic Warmup + bounded damage shaping (Act 1 held at `89.0%` blind).
3. **Harvested Event-Only Encounter (`MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER`)**: Filtered harvested states against `valid_encounters`, keeping 356 clean Act 2/3 starts.
4. **Core Scientific Discovery**: Swapping in a `+5.0%` stronger Hive combat model barely moved 3-Act Act 2 clear (`5% → 5%–8%`), quantitatively proving two deeper walls:
   - **11 Core Mechanics Invisible (`__UNKNOWN__` slot 0)**: Act 2/3 Boss mechanics (`Sandpit`, `FranticEscape`, `CrabRage`, `BackAttack L/R`, `Reattach`, `WitheringPresence`, `Adaptable`) and late-game Ironclad powers (`Plating`, `Inferno`, `CrimsonMantle`, `Cruelty`).
   - **Weak Decks Entering Act 2**: Current macro arrives in Act 2 with only `0.5` upgraded cards and `4.3` Strikes.

## 3. Benchmarks & ONNX Export
- **Standalone 300 Multi-Act Blind Combats ([`contracts/stage7a_combat_seeds.json`](../contracts/stage7a_combat_seeds.json))**: Stage 4 ONNX `73.0%` (`A1 88.0%` / `A2 70.0%` / `A3 61.0%`) → **Iteration 1 ONNX `74.7% (+1.7%)`** (`A1 89.0%`, **`A2 Hive 75.0% (+5.0%)`**, `A3 60.0%`).
- **Locked 100 Blind 3-Act Full Runs ([`experiments/stage7a_multiact_eval/summary.md`](../experiments/stage7a_multiact_eval/summary.md))**:
  - `Stage 6 Baseline (Stage 4 Combat + Stage 6 Macro)`: Act 1 `70%` / Act 2 `5%` / Victory `0%` (avg floor `25.03`)
  - `It-01 Combat + Stage 6 Macro`: Act 1 **`71%`** / Act 2 `5%` / Victory `0%` (avg floor **`25.35`**)
  - `It-01 Combat + Stage 5 Macro`: Act 1 `67%` / Act 2 **`8% (+3%)`** / Victory `0%` (avg floor `25.18`)
  - `It-01 Combat + Heuristic Macro`: Act 1 `37%` / Act 2 `4%` / Victory **`1%`** (avg floor `19.74`)
- **ONNX Package ([`experiments/stage7a_combat_package/`](../experiments/stage7a_combat_package/))**: `1.3 MB`, `120/120` `Top-1 = 100.0%` / `Top-3 = 100.0%`, CPU P95 **`0.205 ms`**, 100% drop-in compatible with Stage 3 C# Overlay.

---

# Iteration 2 · Fair Determinized Information-Set Search (`Combat::determinize`)

## 1. Design & Strict Fairness Guarantee
- **Engine ([`infoset_search.py`](../python/sts2_rl/stage7_opt/infoset_search.py) + [`eval_7b.py`](../python/sts2_rl/stage7_opt/eval_7b.py))**: Uses `sts2-core`'s `Combat::determinize(seed)` to re-shuffle the unseen draw pile and re-seed hidden RNG across $K$ possible worlds (zero hidden-information leakage). Expands Top-$B$ candidates for up to $D$ plies under a strict wall-clock budget, backing up non-terminal leaves via the frozen Iteration 1 Critic $V(s)$. Triggered only when pure policy Top-1 probability falls below `0.90`.
- **Act-Adaptive Triggering (`search_all_from_act=1`)**: Keeps Act 1 hallway fights instant (pure 0.2 ms policy) while searching Act 1 Elites/Bosses and all Act 2/3 rooms.

## 2. Benchmarks (Pure Policy vs Search & Latency Reported Separately)

### Single Combat · 300 Preset-Deck Fights (`contracts/stage7a_combat_seeds.json`)
- **Pure Policy (It-01 ONNX, 0 search)**: `74.7%` (`A1 89.0%` / `A2 75.0%` / `A3 60.0%`, Win HP Loss `22.4`, P95 `0.6 ms`)
- **It-02 Fast Search (`B=3, K=4, D=14, <=25ms`)**: **`78.7% (+4.0% CI [+0.7%, +7.3%])`** (`A1 94.0%` / `A2 78.0%` / `A3 64.0%`, Win HP Loss **`18.5`**, trig `63.5%`, override `21.0%`, Search P95 `33.7 ms`)
- **It-02 Deep Search (`B=4, K=6, D=24, <=55ms`)**: **`81.3% (+6.7% CI [+3.3%, +10.0%])`** (`A1 94.0%` / **`A2 80.0%`** / **`A3 70.0% (+10.0%)`**, Win HP Loss `19.2`, trig `65.8%`, override `23.7%`, Search P95 `73.7 ms`)

### Full Run · 100 Locked Blind Runs (`contracts/stage6_3act_seeds.json`, [`experiments/stage7b_search/summary.md`](../experiments/stage7b_search/summary.md))
- `Pure It-01 Combat + Stage 6 Macro`: Act 1 `71%` / Act 2 `5%` / Victory `0%` (Avg Floor `24.83`, 0 ms search)
- `It-02 Elite+Boss Search + Stage 6 Macro`: Act 1 `75% (+4%)` / Act 2 **`10% (+5%)`** / Victory **`1%`** (Avg Floor `25.59`, trig `20.2%`, Search P95 `51.8 ms`)
- **`It-02 Act-Adaptive Search + Stage 6 Macro`**: Act 1 **`75% (+4%)`** / Act 2 **`15% (3×, +10.0% CI [+3.0%, +17.0%])`** / Victory `0%` (Avg Floor **`28.11`**, trig `43.1%`, Search P95 **`52.7 ms`**)
- **`It-02 Act-Adaptive Search + Stage 5 Macro`**: Act 1 `73% (+6%)` / Act 2 **`15% (+7%)`** / Victory **`1%`** (Avg Floor `26.91`, trig `40.2%`, Search P95 `52.5 ms`)

## 3. Concrete Override Case Study (`THE_INSATIABLE_BOSS`, seed `72181`)
- Pure It-01 died; It-02 Deep Search won on Turn 7 at `72/85 HP` by overriding Turn-1 `Bash+` (`62%`) → `FlameBarrier+` (`6%`), Turn-2 premature potion (`71%`) → `Juggernaut+` (**`2%` prior**), and Turn-3 `FranticEscape` (`40%`, `Q=+0.448`) → a second `Juggernaut+` (`22%`, **`Q=+0.815`**), melting the 321-HP Boss before `Sandpit` ever hit 0.
- **Why Act 3 jumped +10.0%**: Even while the neural encoder remains blind to 11 Act 2/3 powers, lookahead executes the real Rust rules engine during rollouts and discovers their multi-turn consequences directly. Next up: **It-03 (`?` Event & Boss Power Vocabulary)** so the neural policy sees them natively at `0.2 ms`!

---

# Iteration 3 · `?` Event Semantics + Act 2/3 Boss & Late-Game Power Vocabulary

## 1. Architecture & Exact Zero-Loss Net2Wider Transfer (Zero Rust Changes Needed!)
- **Combat Protocol v2 ([`contracts/stage7c_combat_protocol.json`](../contracts/stage7c_combat_protocol.json) & [`protocol_7c.py`](../python/sts2_rl/stage7_opt/protocol_7c.py))**: Expanded power vocabulary from `39 → 103` (+64 Act 2/3 Boss & Ironclad late-game powers: `Sandpit`, `CrabRage`, `BackAttackLeft/Right`, `Surrounded`, `Reattach`, `WitheringPresence`, `Adaptable`, `Nemesis`, `Plating`, `Inferno`, `CrimsonMantle`, `Cruelty`, etc.) and card vocabulary from `103 → 137` (+34 Boss/token/colorless cards: `FranticEscape`, `GiantRock`, `Wither`, `Toxic`, `Infection`, etc.).
  - Exact Net2Wider transfer from Iteration 1 (`state_mlp.0.weight`, `enemy_in.0.weight`, `card_emb.weight` copying `__UNKNOWN__` row for new cards) achieved step-0 **`max_logit_diff = 9.54e-7, max_val_diff = 0.00`**.
  - Fine-tuned 2 seeds (`380K` steps, `dev` winner `seed 0`: `70.0% → 75.0%` multi-act dev with Act 1 held at `88.3%` and Act 3 `+8.7%`).
- **Semantic `?` Event Macro Encoder (`SemanticThreeActMacroEncoder`)**: Rust `src/main.rs` already emitted `event_id`, `tag`, and `text_key` on every `event_option` — Stage 6 was discarding them and encoding only `index / 4.0`. Iteration 3 appends a 32d signed `event_id` hash to `state_vec` (`147 → 179`) and appends `event_id` hash (32d) + `(event_id, tag, text_key)` hash (32d) + 12 explicit semantic flags (`LEAVE/HEAL/BUY/UPGRADE/REMOVE/RELIC/CARD/POTION/FIGHT/CURSE/BIG/SMALL`) to `action_feats` (`80 → 156`).
  - Exact Net2Wider transfer from Stage 6 Macro achieved step-0 **`max_logit_diff = 0.00, max_val_diff = 5.96e-8`**.
  - Co-trained with `It-03 Combat v2 ONNX` (`warmstart s=0` beat `scratch s=1` on dev: `A1 91.7% / A2 18.3% / V 1.7% / Flr 32.43` pure neural, peaking at `A1 96.7% / A2 30.0%`!).

## 2. Benchmarks & Clean Ablation Waterfall ([`experiments/stage7c_semantics/summary.md`](../experiments/stage7c_semantics/summary.md))
- **Single Combat (300 locked fights)**:
  - `It-01 Pure`: `74.7%` (`A1 89% / A2 75% / A3 60%`, HP loss `22.4`)
  - `It-03 Pure (103 powers)`: `73.7%` (`-1.0%` within noise, cleaner HP loss `21.5`; `KNOWLEDGE_DEMON_BOSS` jumped `30% → 50%`)
  - `It-03 + It-02 Fast Search (33.5 ms P95)`: **`81.3%`** (`A2 Hive 83.0%`, `+2.6%` over `It-01 + Fast Search`!)
  - `It-03 + It-02 Deep Search (73.4 ms P95)`: **`81.7% (+7.0% CI [+3.3%, +10.7%])`** (`A1 95.0% / A2 82.0% / A3 68.0%`, HP loss **`18.5`**)
- **Full Run (100 locked blind 3-Act seeds — exact step-by-step isolation)**:
  - `Stage 6 Baseline (Stage 4 Combat + Stage 6 Macro)`: `A1 70% / A2 5% / Vic 0% / Flr 24.52`
  - `Iteration 1 Combat + Stage 6 Macro (Pure)`: `A1 71% / A2 5% / Vic 0% / Flr 24.83`
  - **`Iteration 3 Combat v2 + Stage 6 Macro (Pure)`** *(isolates 103-power vocab!)*: `A1 70% /` **`A2 11% (2.2×!)`** `/ Vic 0% / Flr 25.35`
  - **`Iteration 3 Combat v2 + It-03 Semantic Macro (Pure, 0 ms search!)`**: **`A1 88% (+17%) / A2 17% (3.4×, +12.0% CI [+4%, +21%])`** `/ Vic 0% / Flr 30.75 / Relics 7.7`
  - **`Iteration 3 Full + It-02 Elite+Boss Search (47.8 ms P95)`**: **`A1 91% / A2 24% (4.8×) / Vic 1%`** (`S6TST70`) `/ Flr 31.77`
  - **`Iteration 3 Full + It-02 Act-Adaptive Search (48.2 ms P95)`**: **`A1 93% / A2 29% (5.8×, +24.0% CI [+15%, +34%]) / Vic 2%`** (`S6TST14`, `S6TST87`) `/ Flr 33.58 / Relics 8.3`

## 3. `?` Event Behavioral Audit & Exposed Iteration 4 Bottleneck
- **Blind Button-0 Collapse Completely Cured**: Across 100 blind runs, Stage 6 clicked Button `[0]` **`502/502` times (`100.0%`)** across all 46 events (including clicking `[0] DECIPHER` 70 times on `TabletOfTruth`). Iteration 3 broke the collapse completely (`[0]: 221 / [1]: 292 / [2]: 35 / [3]: 3`), smashing `TabletOfTruth` (`100%`) and making dynamic state-dependent choices in `ColossalFlower`, `SelfHelpBook`, `Trial`, `WelcomeToWongos`, and `FakeMerchant`.
- **Dual ONNX Export Parity**:
  - Combat v2 (`experiments/stage7c_combat_package/model.onnx`): `1.46 MB`, `120/120` Top-3 `100.0%`, **`0.206 ms`** CPU P95.
  - Semantic Macro (`experiments/stage7c_macro_package/model.onnx`): `962 KB`, `80/80` Top-1 `100.0%`, **`0.155 ms`** CPU P95.
- **Next Bottleneck Exposed for It-04**: With `93%` Act 1 clears and `29%` Act 2 clears, **27 of 29 Act-3 entrants die in Act 3** carrying bloated **`33.0`-card decks**! Iteration 4 will directly target late-game deck slimming, Strike removal, Smith upgrades, and Act 3 Boss scaling.

---

# Iteration 4 · Late-Game Deck Discipline, Campfire Smithing & Act 2/3 Boss Mastery

## 1. X-Ray Diagnosis & Why It-03 Collapsed to 100% Campfire `HEAL`
Auditing Iteration 3 Pure across the 100 blind 3-Act runs revealed three massive pathologies:
1. **`0 / 534 (0.0%)` Campfires Smithed** — the AI clicked `HEAL` 100% of the time even at `66/80` or `80/80` HP.
2. **Extreme Deck Bloat & Zero Shop Removals** — `73.2%` card pick rate even in Act 3 (`30.1` cards entering Act 3; one harvested run exceeded 50 cards!) and only `4` Shop card removals across 100 runs.
3. **Half of All Deaths at the Act Boss** — `51%` of Act 2 deaths (`36/71`) happened at the Act 2 Boss and `53%` of Act 3 deaths (`9/17`) happened at the Act 3 Final Boss.

### Key RL Learning: Why Didn't It-03 Learn That `SMITH` Beats a Wasted 30% `HEAL`?
Even though `SMITH` is *theoretically* learnable from long-horizon returns, three compounding On-Policy RL dynamics locked the policy into `100% HEAL`:
1. **Short-Term SNR vs Delayed Variance**: `HEAL` gives immediate `+24 HP` survival over the next 2 floors (high SNR), while `SMITH` gives `0` immediate HP, requires a secondary `card_select` screen (where early random picks upgrade junk cards), and spreads its benefit over 15–30 noisy future combats.
2. **On-Policy Exploration Lock-In**: Early PPO pushed `P(HEAL) -> 99.9%`; once entropy annealed, On-Policy rollouts stopped sampling `SMITH` completely, so the network never saw counterexamples even at full HP.
3. **Feature Aliasing**: Encoding raw `heal_amount / max_hp = 0.30` even at `80/80` HP hid the fact that effective healing was `0.0`, forcing the network to discover a nonlinear interaction `min(0.30, 1 - hp_ratio)` without exploration data.

## 2. Architecture & Strict Separation of Concerns
- **Combat v3 ([`train_7d_combat.py`](../python/sts2_rl/stage7_opt/train_7d_combat.py))**: Keeps zero macro/map leakage (exact `stage7c_combat_protocol.json`). Harvested **868 real Act 2/3 starts** from It-03 runs (`243` Boss/Elite/Act 3) + 50% Act 2/3 Boss curriculum; `seed 1` reached a new multi-act `dev` peak of **`76.2%`** (`A1 91.7% / A2 76.0% / A3 65.0%`).
- **Deck-Discipline Macro ([`protocol_7d.py`](../python/sts2_rl/stage7_opt/protocol_7d.py) + [`train_7d_macro.py`](../python/sts2_rl/stage7_opt/train_7d_macro.py))**: `DeckQualityMacroEncoder` (`state 179->189`, `act 156->162`, Net2Wider zero-loss transfer verified at `ldiff=2.98e-7`) exposes `effective_heal`, `wasted_heal`, `upgraded_frac`, `upgradable_frac`, `starter_strike/defend_frac`, and `deck_bloat_over_18`, paired with tiny anti-collapse exploration nudges (`+0.07` Smith / `+0.08` Remove / `-0.05` wasted Heal / `-0.025` bloat pick — 50×–100× smaller than Act clears & Victory). *Debugging Diary*: `scratch s=1` collapsed (`A1=0%`) under shaping without pre-trained survival skills, whereas `warmstart s=0` vaulted pure-neural `dev` Act 2 clear from `20.0% -> 33.3%` while trimming decks `30.4 -> 25.9`!

## 3. Benchmarks & Before->After X-Ray ([`experiments/stage7d_scaling/summary.md`](../experiments/stage7d_scaling/summary.md))
- **Single Combat (300 fights)**:
  - `It-04 Combat v3 Pure`: `74.7%` (`+1.0%` vs It-03, Win HP Loss dropped `21.5 -> 20.0`).
  - **`It-04 Combat v3 + It-02 Deep Search`**: **`84.0%` (252/300, `+10.3% CI [+7.0%, +14.0%]` vs It-03 Pure — ALL-TIME RECORD!)** (`A1 93.0% / A2 85.0% / A3 74.0%`, Act 2/3 Bosses doubled **`18.3% -> 38.3%`**!).
- **Full Run (100 blind 3-Act seeds)**:
  - `It-03 Full (Pure, 0 search)`: `A1 88% / A2 17% / Vic 0% / Flr 30.75 / Deck 30.6`
  - **`It-04 Combat v3 + It-03 Macro (Pure, 0 search!)`**: `A1 88% /` **`A2 21%`** `/` **`Vic 1%`** (`S6TST70` — **first-ever pure-neural 0-search Full-RL 3-Act Victory!**)
  - **`It-03 Combat v2 + It-04 Macro (Pure, 0 search)`**: `A1 87% /` **`A2 24% (4.8× Stage 6)`** `/ Flr 31.99 / Deck 22.9`
  - **`It-04 Full + It-02 Elite+Boss Search (47.7 ms P95)`**: `A1 89% /` **`A2 40% (8.0×)`** `/` **`Vic 4% (4/100)`** (`S6TST30, 35, 80, 87`) `/ Flr 34.44`
  - **`It-04 Full + It-02 Act-Adaptive Search (48.2 ms P95)`**: **`A1 91% / A2 44% (8.8×, +27% CI [+17%, +37%])`** `/ Vic 1% /` **`Flr 36.13`**
  - **`It-03 Combat v2 + It-04 Macro + It-02 Act-Adaptive (48.1 ms P95)`**: `A1 88% /` **`A2 45% (9.0× Stage 6!)`** `/` **`Vic 4% (4/100)`** (`S6TST16, 71, 80, 88`) `/ Flr 35.85 / Deck 25.6`
- **Before -> After X-Ray (100 blind runs, Pure)**:
  - Campfire Smithing: **`0/534 (0.0%) -> 214/568 (37.7%)`**
  - Shop Card Removals: **`4 -> 197 (49×!)`**
  - Card Reward Pick Rate: **`73.2% -> 59.0%`**
  - Act 3 Entry Deck / Upgrades: **`30.1 cards / 2.8 upg -> 23.3 cards (-6.8) / 4.8 upg (+71%)`**
- **Dual ONNX Export Parity**:
  - Combat v3 (`experiments/stage7d_combat_package/model.onnx`): `1.46 MB`, `120/120` Top-3 `100.0%`, **`0.212 ms`** CPU P95.
  - Deck-Discipline Macro (`experiments/stage7d_macro_package/model.onnx`): `973 KB`, `80/80` Top-1 `100.0%`, **`0.154 ms`** CPU P95.

---

# Iteration 5 · Zero-Blindspot 305-Relic Vocab & Strike-vs-Defend Precision

## 1. Automated Forensic Diagnosis (`diagnose.py`) → Two Surgical Fixes
Running our new reusable forensic CLI [`python/sts2_rl/stage7_opt/diagnose.py`](../python/sts2_rl/stage7_opt/diagnose.py) on Iteration 4 exposed two striking hidden bugs:
1. **106 Unknown Relics (Macro) & 58 Unknown Relics (Combat)**: 17 of 18 common Ancient/Energy Boss relics (`PhilosophersStone`, `PaelsFlesh`, `PumpkinCandle`, `WhisperingEarring`, `RunicPyramid`, `SneckoEye`, etc.) mapped to `__UNKNOWN__`.
2. **97.1% Wrong-Card Removal & Smithing**: Because `DefendIronclad` sorted alphabetically ahead of `StrikeIronclad`, It-04 deleted **`199/205` `DefendIronclad` and `0` `StrikeIronclad`** — and Smithed `DefendIronclad` #1 (`58×`), leaving Act 3 decks with `5.00` Strikes and only `1.65` Defends!

### Surgical Upgrades (`protocol_7e.py`, `train_7e_combat.py`, `train_7e_macro.py`)
- Expanded vocabulary to **ALL `305` STS2 Relics + `125` Powers + `178` Cards** (`contracts/stage7e_protocol.json`), transferring both Combat (`max_diff = 2.38e-7`) and Macro (`max_diff = 1.43e-6`) via exact zero-loss Net2Wider.
- Added explicit `+1 Max Energy` & bonus-energy relic flags plus strict `Strike` removal vs `Defend` protection & non-starter core Smithing signals.

## 2. Benchmarks & Forensic Verification ([`experiments/stage7e_eval/summary.md`](../experiments/stage7e_eval/summary.md))
- **Single Combat (300 fights)**:
  - **It-05 Combat v4 Pure (0 search)**: **`78.0% (+3.3% vs It-04!)`** (`A1 93.0% / A2 76.0% / A3 65.0%`).
  - **It-05 Combat v4 + It-02 Deep Search**: **`85.0%` (`255/300` — ALL-TIME RECORD!)** (`A1 96.0% / A2 88.0% / A3 71.0%`, **Act 2/3 Bosses `41.7%`**, HP loss **`18.9`**).
- **Full Run (100 blind 3-Act seeds)**:
  - `It-04 Combat v3 + It-05 Macro (Pure, 0 search)`: `A2 29% (5.8×)` + **`1/100` pure-neural Victory** (`S6TST16`).
  - **`It-05 Full + It-02 Act-Adaptive (47.4 ms P95)`**: **`A2 47% (9.4×)`** · **`3-Act Victory 6% (6/100, +6.0% CI [+2.0%, +11.0%])`** (`S6TST2, 16, 21, 39, 92, 93`) · Avg Relics **`9.0`**.
  - **`It-03 Combat v2 + It-05 Macro + It-02 Act-Adaptive (47.4 ms P95)`**: **`A2 50% (10.0× Stage 6!)`** · **`3-Act Victory 5% (5/100)`**.
- **Forensic Verification (`diagnose.py`)**:
  - Unknown Relics: `106 / 58` → **`0 / 0`**!
  - Top Removed: `199 Defend / 0 Strike` → **`184 StrikeIronclad / 2 Clumsy / 0 Defend`**!
  - Top Smithed: `#1 Defend (58×)` → **`Thunderclap (55), Bash (36), Anger (33), TwinStrike (19), FightMe (17), Uppercut (14)`**!
  - Act 3 Entry: `strikes 5.00 → 2.59`, `defends 1.65 → 4.11`, `upg 4.8 → 5.3`!
- **Next Target (Iteration 6) Caught Immediately by `diagnose.py`**: `SMITH` (`+0.06`) + `cancel_select` (`-0.03`) created a positive-sum reward-hacking loop (`19,225` Smith clicks = `98.5%` Smith, refusing to heal at low HP and dropping Act 1 clear `85% → 72%`). Fixing that loophole to reward confirmed upgrades only + restoring low-HP campfire healing is queued immediately for **Iteration 6**!
- **Dual ONNX Parity**: Combat v4 (`1.50 MB`, `120/120` Top-3, **`0.210 ms`** P95) + It-05 Macro (`1.06 MB`, `80/80` Top-1, **`0.144 ms`** P95).

---

# Iteration 6 · Loop-Proof Campfire Shaping & Hooked Max Energy

7E combat and 7F macro follow the **Handcrafted Reward** track. The training code automatically applies scoring rules written by the team. See the parallel [Terminal Reward training log](#transformer-training-log).

## 1. Stage Overview: Training Data × Modeling/Algorithm Tech
- **Training data**: On-policy rollouts on the 3-Act macro environment (`Neow → Map → Rewards → Campfires → Shops → Boss`, Acts 1–3), with the frozen It-05 Combat v4 ONNX package playing every fight. No offline dataset.
- **Model**: Same `MacroCandidateActorCritic` as It-05 (`state=264d`, `act=168d`, `state_hidden=224`, `cand_hidden=96`, ~200K params). **No scaling**: It-06 changes only the reward and one bridge bug.
- **Algorithm**: PPO warm-started from the It-05 macro (`from_7e`, seed 0). A second seed started from a clean It-04 macro via Net2Wider (`from_7d`, seed 1).

## 2. Diagnosis → Fixes (Architecture & Engineering Details)
`diagnose.py` on It-05 found two issues:
1. **Campfire reward hacking**: `SMITH` paid `+0.06` when the rest option was *clicked*, while `cancel_select` cost only `-0.03`. Opening Smith and cancelling was net positive, so the policy farmed it: `19,225` Smith clicks (`98.5%`), `13/100` runs timed out in menu loops, and Act 1 clear fell `85% → 72%`.
2. **Bridge energy bug**: [`src/main.rs`](../src/main.rs) reported base `p.max_energy` (`3`) instead of the hooked `s.max_energy()`, so `+1 Energy` relics were invisible to both brains. Fixed in `66ceb94`.

Fix in [`train_7f_macro.py`](../python/sts2_rl/stage7_opt/train_7f_macro.py) (`Cycle6MacroEnv`): **shaping fires only on irreversible state deltas, measured after the engine step**:

| Event | Shaping | Condition |
| --- | ---: | --- |
| `cancel_select` / `deselect_card` | `-0.08` | Always (any open → cancel cycle is now strictly negative) |
| Click `SMITH` / open removal screen | `0.00` | Opening a cancellable submenu earns nothing |
| Confirmed upgrade (non-starter) | `+0.08` / `+0.02` | Upgraded count actually increased; `hp ≥ 50%` / `< 50%` |
| Confirmed upgrade of Strike/Defend | `-0.03` | Only when a non-starter upgrade was available |
| Confirmed removal of Strike / Curse | `+0.14` | Strike/Curse count actually decreased |
| Removing Defend while Strikes remain | `-0.06` | |
| Campfire `HEAL` | `+0.04` / `-0.05` | `hp < 45%` / `hp ≥ 85%` |
| `+1 Max Energy` relic pickup | `+0.14` | `MAX_ENERGY_RELICS` set |
| Non-Power pick at deck ≥ 20 / skip | `-0.015…-0.05` / `+0.02` | Deck-bloat discipline |
| Reach Act 3 / 3-Act Victory | `+0.50` / `+2.00` extra | Terminal bonus on top of env reward |

## 3. Loss, Update Loop & Debugging Diary
- **PPO**: `γ = 0.995`, clip `0.2`, target KL `0.025` (early stop at `1.5×`), entropy `0.040 → 0.005` (resume: `0.025 → 0.005`), lr `1.6e-4` (resume: `1.1e-4`), 16 envs, dev eval every 15 updates on 60 dev seeds.
- **Checkpoint selection**: composite `3.5·Victory + 1.2·Act2 + 0.4·Act1 − 0.25·timeouts`. A looping checkpoint can never be picked as best.
- **Diary 1: the fix worked within 38K steps.** The first run (on the RTX 4090 PC) hit its best dev score at step `38,400`: A1 `76.7% → 93.3%`, A2 `33.3% → 36.7%`, timeouts `7 → 0`, 2/60 pure victories.
- **Diary 2: more steps did not help.** A 160K-step resume from that checkpoint never beat it. The final checkpoint regressed to A1 `90.0%` / A2 `28.3%` / V `1.7%` and 1 timeout. The exported package uses the step-38.4K weights. Lesson: once the bug is gone, longer training on 60 dev seeds overfits noise. Use multi-seed early stopping and a bigger dev set before training longer.
- **Diary 3: hardware.** The macro model is tiny and training is bound by one Python process (~140% CPU, while the 16 Rust bridges each sit at ~7%). The RTX 4090 gives no speed-up. The full 100-seed eval (7 arms + diagnosis) takes ~3.5 min on an M4 Max, so later 7-series training runs on the Mac.
- **Diary 4: seed 1 (`from_7d`)** was stopped at 38.4K steps behind seed 0 (dev A1 `88.3%`, A2 `30.0%`).

## 4. Benchmarks & Forensic Verification ([`experiments/stage7f_eval/summary.md`](../experiments/stage7f_eval/summary.md))
- **Full Run (100 blind 3-Act seeds)**:
  - `It-05 Full (Pure, 0 search)`: `A1 72% / A2 27% / Vic 0% / Flr 29.92`
  - **`It-06 Full (It-05 Combat v4 + It-06 Macro, Pure)`**: **`A1 88% (+16%, CI [+8%, +25%])`** `/ A2 35% (+8%, CI [-3%, +19%]) / Vic 1%` (`S6TST26`) `/ Flr 34.17`
  - `It-04 Combat v3 + It-06 Macro (Pure)`: `A1 92% / A2 39% / Vic 2%` (`S6TST26, 76`)
  - `It-06 Full + It-02 Elite+Boss Search (64.5 ms P95)`: `A1 92% / A2 44% / Vic 5%` (`S6TST5, 46, 52, 54, 76`)
  - **`It-06 Full + It-02 Act-Adaptive Search (67.2 ms P95)`**: **`A1 92% / A2 49% (+22% vs It-05 Pure, CI [+11%, +33%]) / Vic 3%`** `/ Flr 37.54`
  - `It-04 Combat v3 + It-06 Macro + It-02 Act-Adaptive`: `A1 95% / A2 47% / Vic 3%`
  - Search arms use a 40 ms wall-clock budget, so they move ±1–3 runs between repeats. Pure arms are deterministic.
- **Forensic verification (`diagnose.py`, It-06 Pure)**:
  - Smith share **`98.5% → 39.3%`** (`242/616`), timeouts **`13 → 0`**.
  - Act 3 entry: `deck 23.0 / upg 5.2 / strikes 2.83 / defends 3.83`, `max_energy {3: 18, 4: 15, 5: 2}`. Before the bridge fix, every run showed `{3: …}` only.
  - Top Removed: `StrikeIronclad 181 / Defend 3 / Clumsy 2`. Top Smithed: `Anger 43, StrikeIronclad 29, PommelStrike 27, TwinStrike 25`.
- **Caveat**: Combat v4 was trained before the bridge fix and never saw `max_energy > 3`. The pure `It-04 Combat + It-06 Macro` arm scoring higher than `It-05 Combat + It-06 Macro` (A2 `39%` vs `35%`) is within noise but may hint at that distribution shift.
- **Next target (Iteration 7)**: `53/99` pure losses happen in Act 2 (`33` at the Act 2 Boss, boss HP left `29%`), and the policy still Smiths `StrikeIronclad` (`29×`) even though Strike is its #1 removal.

## 5. ONNX Export Parity
- It-06 Macro (`experiments/stage7f_macro_package/model.onnx`): `1.06 MB`, `sha256=5ed50f263838`, `80/80` Top-1 `100.0%`, max prob diff `1.1e-6`, CPU P50/P95 **`0.172 / 0.214 ms`**.
- Combat is unchanged: It-05 Combat v4 (`experiments/stage7e_combat_package`).

---

# Iteration 7 · Act 2 Boss Deep-Dive, Boss-Readiness Macro & Look-Once-Then-Decide Guard

## 1. Stage Overview: Training Data × Modeling/Algorithm Tech
- **Goal**: It-06 left `53/99` pure losses in Act 2 (`33` at the Act 2 Boss). It-07 diagnoses why, fixes the observed causes, and **does not scale the model** (combat ~360K, macro ~200K params).
- **Combat v5**: PPO fine-tune of It-05 Combat v4 on `1,842` real Act 2/3 starts harvested from It-06 runs on the fixed max-energy bridge (`215` Boss fights, `463` starts with max energy ≥ 4), plus the It-04 synthetic Boss-heavy curriculum.
- **It-07 Macro**: PPO fine-tune of the It-06 macro, playing every fight with Combat v5.
- **Protocol changes** (learned from It-06): 3 training seeds per experiment; curves written to `train_log.jsonl`; checkpoints chosen by a fixed rule (last checkpoint of seed 0) instead of argmax over noisy dev scores; fresh `S7GDEV*` full-run dev seeds; the locked 100 test seeds are run once at the end.

## 2. Diagnosis: Act 2 Boss Deep-Dive ([`diagnose_act2_boss.py`](../python/sts2_rl/stage7_opt/diagnose_act2_boss.py))
Per-fight replay of all 68 Act 2 Boss fights in the It-06 pure test runs (won 35 / lost 33):

| Entering the Act 2 Boss | Won | Lost |
| --- | ---: | ---: |
| HP ratio | `89%` | `81%` |
| Potions | `2.43` | `1.36` |
| Upgraded cards | `5.2` | `4.6` |
| Max energy 4 | `7/35` | `2/33` |

- **Win rate by HP entering the Boss**: `≥ 80%` → `60%`, `60–80%` → `29%`.
- **Losers drank 3× more potions in hallway fights** (`64` vs `20`), and died with `0` unused potions.
- **All 29 starter Smiths had a better option** (Bash 18×, Thunderclap 17×, TwinStrike 16×, …).
- **Engine fact** (Spireborn `enter_next_act`): at A0 the next act's Ancient heals all missing HP, and the run ends after the Act 3 Boss, so **HP left after any Boss fight is worthless**.

### Hypotheses tested and rejected
- **"Potions are the cause"**: changing only the hallway potion rule (HP threshold 35 → 20, lethal-only, never) left potions entering the Boss unchanged (`2.14 → 2.21`) and moved Act 2 clear by `+2%…+6%`, all CIs including 0. Low potions are a **symptom** of weak decks getting into danger in hallway fights, not the cause.

## 3. Fixes, Loss & Debugging Diary
### 3.1 Combat v5: win-only Boss reward ([`train_7g_combat.py`](../python/sts2_rl/stage7_opt/train_7g_combat.py))
The It-04/It-05 boss-focused env paid `max(0.20, 1 − 0.35 · hp_loss / max_hp)` on **every** win, Boss fights included. It-07 pays a flat `+1.0` for Boss wins; Monster/Elite wins keep the HP penalty (HP carries over); losses keep `−1.0 + 0.30 · damage_dealt_fraction`.

- **Diary: single-combat dev barely moved** (all seeds `73–76%`, Boss `24–31%` on 55 Boss cases) and PPO KL stayed tiny (`0.0003–0.002`): with It-05's learning rate the policy changed very little.
- **Diary: checkpoint sweep was noise.** 16 checkpoints on 200 dev runs all landed within `−1.5%…+4.5%` Act 2 of baseline, no CI excluding 0. The final checkpoints of all 3 seeds were consistently small-positive (`+1.5%`, `+3.5%`, `+4.0%`). We stopped the sweep and took seed 0 / last by fixed rule.

### 3.2 Look once, then decide: `CampfireLoopGuard`
It-07 macro seed 2 (first try) re-learned the It-05 `SMITH → cancel_select` loop on `5/200` dev runs at near-full HP: Smithing a starter (`−0.08`) cost exactly as much as cancelling (`−0.08`), and healing at full HP cost `−0.05`, so a greedy policy in an identical state cycled forever. Reward shaping alone cannot rule this out.

Fix (rule, not reward): the policy may open the campfire upgrade picker or the shop removal picker, look, and cancel **once**; reopening it in the same room is masked. In multi-select card screens (e.g. the Act 2 Ancient), `deselect_card` is masked outright: every card is already visible, so a pick is final (the retrained macro looped `select → deselect` 150 times on `S6TST43` before this). Applied identically in training (It-07 env action mask) and in every evaluation / live policy. Removing cancel entirely was considered and rejected: looking at the offered upgrades before committing is legitimate play. Survey of 200 runs: cancel only appears in those two pickers (`537` / `400`) and is never the only legal option. With loops impossible by rule, cancel costs only `−0.01`.

### 3.3 It-07 Macro: Boss readiness ([`train_7g_macro.py`](../python/sts2_rl/stage7_opt/train_7g_macro.py))
- Starter Smith when a better card is offered: `−0.08` (symmetric with `+0.08` for a good upgrade; was `−0.03`).
- Entering the Act 2/3 Boss: `+0.15 · clip((hp_ratio − 0.6) / 0.4, 0, 1)`.
- Victory no longer pays `+0.30 · hp_ratio`.
- **Diary: first try failed (old rules).** Seeds landed at `−4.5% / +5.5% / +4.5%` Act 2 on 200 dev runs (inconsistent sign) and seed 2 looped. After the look-once guard went into the training mask, the retrain was consistent.
- **1000 fresh dev seeds** (`S7GDEV0–999`, Combat v5, pure; CI width ≈ ±3.3% vs ±7% at 200 runs):

| Macro | Act 2 | Δ vs It-06 macro (95% CI) | Victories |
| --- | ---: | ---: | ---: |
| It-06 macro (start) | 34.2% | — | 20 |
| It-07 seed 0 (last, **selected by fixed rule**) | 37.1% | +2.9% [−0.4, +6.2] | 28 |
| It-07 seed 1 (last) | 35.8% | +1.6% [−1.7, +4.9] | 25 |
| It-07 seed 2 (last) | 40.1% | **+5.9% [+2.5, +9.3]** | 28 |

## 4. Benchmarks (100 blind 3-Act test seeds, paired vs It-06)

### 4.1 Full It-07 stack (Combat v5 + It-07 Macro), pure arms are deterministic

| Arm | Act 1 | Act 2 | Victories | Avg Floor |
| --- | ---: | ---: | ---: | ---: |
| It-06 Full (Pure) | 88% | 35% | 1 | 34.17 |
| Combat v5 + It-06 Macro (Pure) | 91% | 36% | 4 | 34.80 |
| **It-07 Full (Combat v5 + It-07 Macro · Pure)** | 86% | **42%** | **5** | 35.56 |
| It-06 Full + It-02 Act-Adaptive Search | 93% | 47% | 4 | 37.38 |
| It-07 Full + It-02 Act-Adaptive Search | 90% | 50% | 7 | 37.71 |

- **It-07 Full vs It-06 Full (pure)**: Act 2 **+7%** [−2, +16], Victory **+4%** [0, +9], Act 1 −2% [−10, +6].
- **Act 2 Boss win rate `51.5% → 58.3%`** (Kaiser Crab 8/18 → 10/22, Knowledge Demon 10/20 → 12/20, The Insatiable 17/30 → 20/30). Starter Smiths `29 → 2` (neither had a better option). `0` timeouts.
- **Watch item**: Act 1 dipped vs Combat v5 + It-06 Macro (`91% → 86%`, CI [−13, +3]).
- **Search arms are not reproducible**: the 40 ms wall-clock budget makes results swing between identical runs (It-07 + Adaptive: `59%` then `50%` Act 2). Conclusions use the pure arms; search needs a fixed simulation count before its numbers can be compared.

### 4.2 Combat v5 alone (with the It-06 macro)

| Arm | Act 1 | Act 2 | Victories | Avg Floor | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| It-06 (It-05 Combat v4 + It-06 Macro · Pure) | 88% | 35% | 1 | 34.17 | 0.0 ms |
| **It-07 Combat v5 + It-06 Macro (Pure)** | 91% | 36% | **4** | 34.80 | 0.0 ms |
| It-06 + It-02 Elite+Boss Search | 95% | 39% | 2 | 35.77 | 66.2 ms |
| **It-07 Combat v5 + It-02 Elite+Boss Search** | 95% | 45% | **5** | 36.81 | 65.8 ms |
| It-06 + It-02 Act-Adaptive Search | 94% | 46% | 2 | 37.47 | 67.8 ms |
| **It-07 Combat v5 + It-02 Act-Adaptive Search** | 94% | 47% | **6** | 37.64 | 68.9 ms |

- Paired 95% CIs: Act 2 `+1%` [−8, +10] (pure), `+6%` [−2, +14] (Elite+Boss), `+1%` [−9, +10] (Adaptive); Victory `+3%` [−1, +8], `+3%` [−2, +8], **`+4%` [0, +9]**.
- **Honest read**: small, consistent gains (3–4 more Victories in every arm), but the **Act 2 Boss win rate itself did not improve** (`51.5% → 49.3%`; Kaiser Crab `8/18 → 8/24`). The gains come from reaching the Boss more often (`68 → 73` fights) and more Act 3 clears. The "HP penalty makes Boss play too cautious" hypothesis is not supported.

## 5. ONNX Export Parity
- It-07 Macro (`experiments/stage7g_macro_package/model.onnx`): `1.06 MB`, `sha256=73e956d5eb46`, `80/80` Top-1 `100.0%`, CPU P95 **`0.105 ms`**.
- Combat v5 (`experiments/stage7g_combat_package/model.onnx`): `1.50 MB`, `sha256=7d43cb119824`, `120/120` Top-3 `100.0%`, max prob diff `5.1e-7`, CPU P50/P95 **`0.141 / 0.157 ms`**. Same It-05 protocol and tensor spec.

## 6. Next Target (Iteration 8)
- 1000-run weakness profile ([`it08_profile_run.py`](../python/sts2_rl/optim/it08_profile_run.py), It-07 pure, 972 losses): deaths at Act 2 Boss `363`, Act 3 Boss `223`, Act 2 Monster `107`. Kaiser Crab is lost `70%` of the time.
- **Correction (diagnostic pitfall)**: the profile first suggested that spreading damage across both claws wins (`68%` vs `0%` when focused; the surviving claw gains +6 Strength and 99 Block from `CrabRage`). That split measured damage share at the **end** of the fight, so it leaked the outcome: winners kill both claws (≈50/50 share), losers die with one claw alive. Measured when the first claw dies, Combat v5 focuses in `99%` of fights and focus does not predict winning. A causal test on `246` real Crab starts ([`it08_crab.py`](../python/sts2_rl/optim/it08_crab.py), same card choices, only the target overridden) gives: model `30.3%`, forced focus `32.1%` (`+1.8%`, CI `[−1.4, +5.1]`), forced spread `9.3%` (`−20.9%`, CI `[−25.2, −16.9]`). Focusing is correct.
- What does separate Crab wins from losses is the state entering the fight: HP `91%` vs `80%`, upgrades `6.2` vs `4.6`, potions `2.2` vs `1.3` (AoE card count is the same, `0.8`).
- Make search reproducible (fixed simulations instead of a wall-clock budget) so search arms can be compared.
- Watch the Act 1 dip; Act 2 Boss is still the #1 killer (`30/72` Act 2 Boss fights lost in It-07 pure).
- Keep the It-07 protocol: 3 seeds, 1000-run dev, fixed-rule checkpoints, test run once.

# Iteration 8 · Card Value, Relic Audit & Reproducible Search

## 1. Stage Overview: Training Data × Modeling/Algorithm Tech
- **Goal**: turn the It-07 weakness profile (Act 2 Boss `363/972` losses, Act 3 Boss `223`) into causal facts before changing any model, then fix what the facts point to. Model sizes unchanged.
- **Method**: every claim comes from a one-change intervention on the same real fight starts or the same replayed run, with paired 95% bootstrap CIs. It-07 showed that grouping by outcome leaks the result (the Kaiser Crab "spread damage" read).
- **Data**: real fight starts harvested from It-07 runs (Act 2/3 normal `4,366`, hard `3,310`, Kaiser Crab `246`, Act 1 `7,424`; [`it08_crab.py`](../python/sts2_rl/optim/it08_crab.py)); a 137-card × 3-act × 3-room value scan ([`it08_card_value_rooms.py`](../python/sts2_rl/optim/it08_card_value_rooms.py)); relic offer traces and counterfactual replays ([`it08_relic_trace.py`](../python/sts2_rl/optim/it08_relic_trace.py), [`it08_relic_force.py`](../python/sts2_rl/optim/it08_relic_force.py), [`it08_relic_shop.py`](../python/sts2_rl/optim/it08_relic_shop.py)).
- **Models**: It-08 Macro = PPO fine-tune of the It-07 macro with deck-value potential shaping ([`it08_macro_shaping.py`](../python/sts2_rl/optim/it08_macro_shaping.py)); combat stays Combat v5; search uses a fixed simulation count ([`it08_search_run.py`](../python/sts2_rl/optim/it08_search_run.py)).

## 2. Diagnosis (Causal Interventions)

| Question | Intervention | Result |
| --- | --- | --- |
| Focus or spread vs Kaiser Crab? | `246` real Crab starts, only the target changed | model `30.3%`, forced focus `32.1%`, forced spread `9.3%` (`−20.9%` [−25.2, −16.9]) |
| What is worth most entering the Act 2 Boss? | real Boss starts (base `47.3%`), one resource added | +1 energy `+23.2%`, full HP `+12.0%`, +1 potion `+9.7%`, +20% HP `+8.0%`, 2 upgrades `+5.8%`, −2 Strikes `+4.2%` |
| Why is the Act 3 Boss a wall? | same (base `7.4%`) + loss shape | every resource adds only a few points (energy `+8.3%`); losses leave the Boss above half HP after ~6 rounds: the deck lacks damage |
| Which cards are under-valued? | 137 cards × 3 acts × Monster/Elite/Boss, 200 real starts per cell, one card added ([`card_value_rooms_v5.json`](../experiments/it08_diag/card_value_rooms_v5.json)) | Boss value vs take rate: rank correlation `0.46`. Demon Form `+15%` at the Act 2 Boss but `−4…−6%` HP per hallway fight; Offering positive everywhere, taken `51/6/0%` by act; Bolas positive everywhere, taken `0%`; Primal Force `+12.8%` at Act 1 Elites, taken `83%` |
| Are relic picks good? | each Ancient option forced and the run played out (`600` runs); each affordable shop relic forced (`400` runs) | cross-fitted value-table Ancient picker vs model: `−0.011` acts [−0.033, +0.012]; forced shop relic vs model: `−0.023` [−0.054, +0.007]. **Not a bottleneck** |
| Does lookahead help the Act 3 Boss? | `236` Act 3 Boss starts, fixed-simulation search | `8.5% → 14.6%` (`+6.1%` [+3.8, +8.5]) |

- **Demon Form, whole runs**: forcing the pick over 3000 dev runs added only `+0.6%` Victories [+0.2, +1.0]; the act × room table agrees that its hallway HP cost cancels most of its Boss value.
- Treasure relics have no choice; Ancient screens appear `2.3` times per run, always 3 options, no skip; shops are mostly spent on card removal (`902` of `1,757` shop actions).

## 3. Fixes, Loss & Debugging Diary
### 3.1 Deck-value potential shaping ([`it08_macro_shaping.py`](../python/sts2_rl/optim/it08_macro_shaping.py))
- Card value in act `a`: `V = Σ_room N_room · (Δwin + k_room · ΔHP_end)` with `N = 6 / 2 / 1` (Monster / Elite / Boss) and `k = 0.15` for hallway rooms, `0.4` for the Boss (calibrated by "+20% HP ≈ +8% Act 2 Boss win rate"). Later acts count `0.5`, each estimate is shrunk by its CI (`m · m² / (m² + se²)`), the k-th copy counts `1/k`, `|V| ≤ 0.5`.
- Potential `Φ(s) = scale · Σ_deck V`, reward `+ γΦ(s′) − Φ(s)` (Ng et al. 1999): it does not change the optimal policy, it only tells the critic immediately what a card is worth.
- **Diary: scale 1 moved picks, not outcomes.** Offering `34% → 42–55%`, Crimson Mantle `71% → 81–86%`, Bolas `0% → 5–8%`, but Act 2 `−0.3 / +2.8 / +2.0%` on 1000 dev runs, all CIs including 0.
- **Scale 3**: all 3 seeds positive (Act 2 `+2.8 / +0.7 / +6.2%`, Victories `+1.0 / +0.8 / +1.5%`). Picking the best seed on the same dev set is itself an argmax, so seed 2 was re-tested on **2000 fresh runs** (`S8MCONF*`):

| Macro (Combat v5, pure) | Act 1 | Act 2 | Δ Act 2 (95% CI) | Victories | Δ Victory (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| It-07 macro | 90.8% | 38.0% | — | 2.5% | — |
| **It-08 macro (scale 3, seed 2, last)** | 91.2% | **42.6%** | **+4.5% [+2.1, +7.0]** | 3.4% | +0.8% [−0.2, +1.8] |

### 3.2 Reproducible search
- `budget_ms = ∞` (B=3, K=6, depth 18, confidence threshold 0.90); search randomness comes only from the state and the run seed (`PYTHONHASHSEED=0`). Two identical runs match decision for decision.
- 1000 fresh dev runs (`S8SRCH*`, It-08 macro):

| Arm | Act 1 | Act 2 | Δ Act 2 (95% CI) | Victories | Δ Victory (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure | 89.7% | 42.3% | — | 3.4% | — |
| Boss-only search | 94.0% | 56.4% | +14.1% [+11.5, +16.8] | 5.6% | +2.2% [+0.8, +3.6] |
| **Elite + Boss search** | 94.4% | **59.5%** | **+17.2% [+14.3, +20.0]** | **7.6%** | **+4.2% [+2.5, +5.9]** |

- Elite + Boss was fixed as the search arm before the blind test.
- **Diary: thread pools were nearly serial.** Search is a Python-heavy loop, so 14 threads queued on the GIL: 42 search runs took `29.9 s` with threads vs `9.9 s` with processes, and the `391 ms` search P95 was contention (`67–85 ms` in a process). Evaluation now uses one process per worker with identical results.

## 4. Benchmarks (100 blind 3-Act test seeds, run once, all arms reproducible)

| Arm | Act 1 | Act 2 | Victories | Avg Floor | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| It-07 Full (Pure) | 86% | 42% | 5 | 35.56 | — |
| It-08 Full (Combat v5 + It-08 Macro · Pure) | 82% | 44% | 4 | 35.11 | — |
| **It-08 Full + Elite/Boss Search** | **92%** | **58%** | **8** | 38.78 | 85 ms |

- vs It-07 pure: search arm Act 1 `+6%` [−2, +14], Act 2 **`+16%` [+4, +28]**, Victory `+3%` [−3, +9]. `8/100` is the best blind result so far, and it is reproducible ([`experiments/it08_final/report.json`](../experiments/it08_final/report.json)).
- **Honest read**: It-08 pure is not distinguishable from It-07 on 100 runs (Act 2 `+2%` [−9, +13]); 100-run CIs are about ±10%, too wide for a 4.5% effect, so the pick improvement rests on the 2000-run re-test. Watch Act 1 (`86% → 82%` here, `90.8% → 91.2%` on 2000 fresh runs).
- The It-07 pure row matches the numbers recorded in It-07 exactly: evaluation is deterministic.

## 5. ONNX Export Parity
- It-08 Macro (`experiments/it08_macro_package/model.onnx`): `1.09 MB`, `sha256=396f6629fbd2`, `80/80` Top-1 `100.0%`, CPU P95 **`0.126 ms`**. Same It-07 tensor spec.
- Combat v5 unchanged (`experiments/stage7g_combat_package`).

## 6. Next Target (Iteration 9)
- Search adds `+17%` Act 2, so the pure combat policy still makes mistakes that a few steps of lookahead can see. Use search-chosen actions as training targets (expert iteration / distillation) to bring the pure policy toward search strength, without scaling the model.
- The Act 3 Boss is still a wall (losses leave it above half HP): the deck needs more damage.
- Keep the protocol: 3 seeds, 1000-run dev, re-test any seed picked on dev on fresh runs, locked test run once, process-parallel evaluation.

# Iteration 9 · Search Distillation & Combat-First Freeze

## 1. Stage Overview: Training Data × Modeling/Algorithm Tech
- **Goal**: It-08 Elite/Boss search added `+17%` Act 2, showing the pure combat policy still made mistakes lookahead could avoid. Distill lookahead into the 360K combat policy via expert iteration without scaling the model, diagnose the Act 3 Boss wall, and freeze an improved combat policy before retraining the macro policy in Iteration 10.
- **Data**:
  - **Round 1**: real Act 2/3 Elite & Boss starts plus Act 1 Boss starts harvested from It-08 + search runs ([`it09_harvest.py`](../python/sts2_rl/optim/it09_harvest.py); train `9,634`, dev `1,940`, split by run). Reproducible `cur` search (`B=3, K=6, D=18, conf=0.90`) replayed train starts to record `179,136` decisions (`152,066` searched, `16,597` overrides) with all root candidates and search values ([`it09_search_targets.py`](../python/sts2_rl/optim/it09_search_targets.py)).
  - **Round 2**: widened train starts with perturbed siblings (`add/remove/smith/relic/hp/potion`, [`it09_perturb.py`](../python/sts2_rl/optim/it09_perturb.py)) to `19,253` valid starts (`9,634` real + `9,619` perturbed) so future macro changes do not leave combat out of distribution. Replayed from Round 1 Distill E using the `strong` teacher (`B=6, K=24, D=18, conf=1.01`, 140 resumable shards), recording **`448,025` decisions** (`420,315` searched, `36,366` overrides, all 6 root candidates saved; [`targets_r2_strong/summary.json`](../experiments/it09_data/targets_r2_strong/summary.json)).
- **Model & Loss**: fine-tune of the 360K `SetCandidateActorCritic` ([`it09_distill.py`](../python/sts2_rl/optim/it09_distill.py)). Round 1 used hard cross-entropy (`override ×2`) + KL + value anchor. Round 2 upgraded to **Boltzmann / MPO policy-improvement targets** $q(c) \propto p_{\text{old}}(c)\exp(Q_{\text{search}}(c)/\tau)$ weighted by $1 + \alpha \cdot \text{gap}$ with cosine LR decay and value anchor `(v − v_old)²`. Fight evaluation: [`it09_eval_fights.py`](../python/sts2_rl/optim/it09_eval_fights.py); locked 100-seed 3-Act evaluation: [`it09_final.py`](../python/sts2_rl/optim/it09_final.py).

## 2. Diagnosis (Causal Interventions & Search Ceiling)
- **1000-run profile** (It-08 + Elite/Boss search, `71` victories): deaths at the Act 3 Boss `401`, Act 2 Boss `204`, Act 3 Monsters `114`, Act 2 Monsters `84`. Act 2 Boss win rates: Kaiser Crab `60%`, The Insatiable `80%`, Knowledge Demon `85%`; the three Act 3 Bosses only `10–19%` despite `85–88%` entry HP.
- **Act 3 Boss round trace** ([`it09_act3_boss_trace.py`](../python/sts2_rl/optim/it09_act3_boss_trace.py), pure, 861 fights, [summary](../experiments/it09_diag/act3_boss_trace_pure_summary.json)):

| Boss | Win | Lost: rounds | Lost: damage / round | Lost: HP lost / round | Won: damage / round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test Subject | 6.2% | 6.15 | 39.4 | 12.9 | 49.9 |
| Queen | 6.7% | 6.11 | 49.9 | 13.0 | 74.8 |
| Aeonglass | 14.9% | 6.41 | 48.3 | 12.6 | 69.1 |

- **Queen targets** ([`it09_queen_target.py`](../python/sts2_rl/optim/it09_queen_target.py), 499 real starts, target only): forcing the Torch Head Amalgam is identical to the model fight for fight (it already focuses the Amalgam); forcing the Queen `+2.2%` [−0.6, +5.0]. Targeting is not the problem.
- **Resource levers** ([`it09_boss_levers.py`](../python/sts2_rl/optim/it09_boss_levers.py), 1,542 Act 3 Boss starts, same seed, one change):

| Change | Test Subject | Queen | Aeonglass |
| --- | ---: | ---: | ---: |
| Base win rate | 6.5% | 8.2% | 17.8% |
| All cards upgraded | +6.3 | +13.6 | +16.5 |
| 1.5× max HP | +11.2 | +16.8 | +22.3 |
| +1 energy | +3.3 | +6.4 | +12.4 |
| Full HP | +1.0 | +3.0 | +4.3 |
| + Vajra (+1 Strength) | +1.6 | +2.0 | +2.6 |
| 3 more upgrades | +0.2 (n.s.) | +2.8 | +2.6 |
| 3 basic cards removed | −0.6 (n.s.) | +5.2 | +3.6 |

- Decks enter with `8.5` of `27` cards upgraded. Large changes help a lot, realistic ones barely: the gap is accumulated deck strength, with no cheap tactical or macro fix. Test Subject's Enrage Strength stays around `2`, so playing Skills is not what loses it.
- **Combat search ceiling** ([`it09_search_ceiling.py`](../python/sts2_rl/optim/it09_search_ceiling.py), 1,940 dev Elite/Boss starts, [`search_ceiling.json`](../experiments/it09_diag/search_ceiling.json)):

| Search strength | Win rate | vs Pure | Act 3 Boss | Act 2 Boss | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure policy (no search) | 69.9% | — | 10.7% | 55.6% | 3 s |
| Current search (`B3 K6 D18`, conf 0.90) | 77.3% | +7.4% | 16.5% | 73.4% | 2 min |
| Always search (`conf 1.01`) | 78.3% | +8.4% | 18.8% | 74.7% | 3 min |
| Double beam (`B6`) | 78.6% | +8.7% | 21.8% | 73.4% | 4 min |
| 4× worlds (`K24`) | 79.5% | +9.6% | 22.2% | 77.0% | 11 min |
| Deeper rollouts (`D48`) | 77.5% | +7.6% | 19.2% | 72.4% | 4 min |
| **Heavy (`B6 K24 D48`, conf 1.01)** | **80.0%** | **+10.1%** | **24.9%** | **76.3%** | 22 min |

  - Adding sampled worlds (`K24`, `+2.2%`) and wider beam (`B6`) capture nearly all headroom; depth 48 adds only `+0.2%`. Even at 11× compute, Act 3 Boss stops at `24.9%`, confirming combat alone cannot solve Act 3 without stronger decks.

## 3. Loss, Update Loop & Debugging Diary
- **Diary 1 — Round 1 agreement drop was noise, not a bug.** Agreement with search fell `90.8% → 83%` after Round 1 because ~50% of overrides have search value gap `< 0.06` (percentiles `0.006 / 0.02 / 0.06 / 0.186 / 0.373`). Round 1 sweep picked **E** (`lr=2e-4, 10 epochs, KL=0.02`), lifting pure dev win rate `69.9% → 72.0%` (`+2.0% [+1.1, +2.9]`; 3 seeds: `+2.0 / +1.3 / +1.8%`). Value-head outcome regression did not help search (`+0.0–0.1%`, critic AUC already `0.83–0.95`).
- **Diary 2 — Round 2 hard one-hot CE broke 7.5% of non-overrides.** On the 448K strong-teacher dataset (`R2_A` / `R2_B` / `R2_C`), hard CE plateaued at `72.8%–73.2%` pure (`+3.2%`), even at `KL=0` (`R2_C`). Breaking down validation accuracy by override gap revealed why: to flip `19%–21%` of overrides, hard one-hot CE chased coin-flip ties (`gap < 0.05`) and broke **`7.5%–8.4%`** of the `92%` non-override decisions the model already got right (`99.98% → 92.5%` / `91.6%`). Meanwhile `R2_A + cur search` jumped to `78.8%` (`+1.5% [+0.4, +2.5]`), proving expert iteration compounds.
- **Diary 3 — Boltzmann / MPO distillation broke through to `74.1%` with zero collateral damage.** Replacing hard one-hot targets with $q(c) \propto p_{\text{old}}(c)\exp(Q_{\text{search}}(c)/\tau)$ (`boltzmann_tau=0.025`, `gap_weight=5.0`, cosine LR; `R2_S2`) kept **`95.6%`** of non-overrides at half the KL (`0.059` vs `0.122`) and jumped another full point on the exact same data to **`74.1%` pure** (`+4.1% [+2.9, +5.3]`; seed 1: `73.5%`; `soft_tau=0.05` `R2_S1`: `74.1%`). Sharper temperatures (`R2_S4=73.1%`, `R2_S5=73.9%`) did not beat `74.1%`, and train-sample pure win rate also sat around `72%` — signaling the 360K model is near its distillation capacity limit (~6 points below the 80% teacher). We froze **`R2_S2`** as the Iteration 9 combat model rather than burning another multi-hour search round on diminishing returns.

## 4. Benchmarks

### 4.1 Fixed Dev Fight Starts (1,940 Elite/Boss starts + 4,366 Act 2 Hallway Monsters, paired)

| Combat model | Pure (1,940) | vs Combat v5 | Act 3 Boss | Act 2 Boss | Act 1 Boss | + Cur Search | Hallway A2 (4,366) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combat v5 (It-07) | 69.9% | — | 10.7% | 55.6% | 91.2% | 77.3% | 97.05% |
| Distill E (Round 1, `cur` teacher) | 72.0% | +2.0% [+1.1, +2.9] | 13.4% | 59.8% | 92.6% | 77.8% | 97.11% |
| Distill R2_A (Round 2, hard CE) | 73.2% | +3.2% [+2.0, +4.5] | 15.3% | 64.1% | 92.6% | **78.8%** | 97.25% |
| **It-09 Frozen (`R2_S2`, Boltzmann)** | **74.1%** | **+4.1% [+2.9, +5.3]** | **15.7%** | **66.4%** | **92.9%** | 78.2% | **97.32%** (+0.27% [+0.02, +0.55]) |

### 4.2 Locked 100 Blind 3-Act Test Seeds ([`experiments/it09_final/report.json`](../experiments/it09_final/report.json), all reproducible)

| Arm (It-08 Macro, 100 locked seeds) | Act 1 | Act 2 | Victories | Avg Floor | Deck | Relics | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| It-08 Full (Combat v5 · Pure) | 82% | 44% | 4 | 35.11 | 23.65 | 9.25 | — |
| **It-09 Combat + It-08 Macro (Pure)** | **91%** (+9% [+3, +16]) | **49%** (+5%) | **5** (+1) | **36.93** | 24.05 | 9.99 | — |
| It-08 Full + Elite/Boss Search | 92% | 58% | 8 | 38.78 | 25.68 | 10.26 | 83 ms |
| **It-09 Combat + It-08 Macro + Elite/Boss Search** | **97%** (+5% [0, +10]) | **63%** (+5%) | **6** (−2, CI [−8, +3]) | **40.07** | 25.78 | 10.74 | 86 ms |

- **Honest read**: pure combat distillation translated cleanly into whole runs — pure Act 1 jumped `+9%` (strictly significant), pure Act 2 hit a new record `49%`, and search set new project records in Act 1 (`97%`), Act 2 (`63%`), and average floor (`40.07`). Victories (`6` vs `8`, CI `[−8%, +3%]`) confirm our Act 3 diagnosis: getting 63 runs to Act 3 will not convert into 15–20+ victories until the macro policy builds stronger Act 3 decks.

## 5. ONNX Export Parity
- **It-09 Combat Package**: [`experiments/it09_combat_package/model.onnx`](../experiments/it09_combat_package/model.onnx) (`1.50 MB`, `sha256=7c9087139a7d`, same `stage7e-combat-v4` 178-card / 305-relic spec).
- **Verification** ([`manifest.json`](../experiments/it09_combat_package/manifest.json)): `120/120` exact Top-1 and Top-3 PyTorch↔ONNX parity (`max_prob_abs_diff = 8.79e-7`, `max_value_abs_diff = 4.77e-7`), **`0.144 ms` P95** CPU inference latency. It-08 Macro (`experiments/it08_macro_package`) unchanged.

## 6. Next Target (Iteration 10): Macro Retraining on Frozen It-09 Combat
- Freeze `experiments/it09_combat_package` and retrain the macro policy for stronger Act 3 decks (re-scanning act × room card values under It-09 combat, improving upgrade/energy/scaling choices).
- Optional fast capacity probe: because the 448K strong-teacher dataset is already on disk (`experiments/it09_data/targets_r2_strong`), testing a wider combat architecture (1.5M–3M params) takes ~15 minutes with zero extra search if more pure-policy headroom is ever needed.

# Iteration 10 · Deck × Relic Combinations, Act 3 Boss Potential & Oracle Ceiling

## 1. Stage Overview: Training Data × Modeling/Algorithm Tech
- **Goal**: It-09 got 63/100 runs to Act 3 but Victories stayed at `5–6`. Keep `experiments/it09_combat_package` frozen, find what an Act 3 deck needs (cards, relics, and **combinations** of them), and retrain the macro toward it.
- **Data**:
  - **Random combination edits** ([`it10_combo_data.py`](../python/sts2_rl/optim/it10_combo_data.py)): `4,483` real Act 2/3 Boss starts (from the It-09 harvest) × `64` edits (add 0–4 cards, remove 0–3 cards, smith 0–4, add 0–3 relics, remove 0–2 relics) × `4` pure It-09 fights = **`1.15M` fights** (21 min, 14 processes).
  - **Targeted pair grid** ([`it10_combo_pairs.py`](../python/sts2_rl/optim/it10_combo_pairs.py)): `1,511` real Act 3 Boss starts × `245` arms (base, every single item, `168` pairs: 12 cards × 12 relics, 18 classic Ironclad card pairs, 6 relic pairs) × `2` fights with common random numbers = `740K` fights.
  - **Whole-run interventions**: forced Act 3 Ancient option ([`it10_ancient_force.py`](../python/sts2_rl/optim/it10_ancient_force.py), 4000 seeds, 2088 screens) and forced Demon Form by act ([`it10_force_demonform.py`](../python/sts2_rl/optim/it10_force_demonform.py), 6000 seeds × 5 arms).
- **Models**: additive vs interaction value models ([`it10_combo_model.py`](../python/sts2_rl/optim/it10_combo_model.py), [`it10_combo_compare.py`](../python/sts2_rl/optim/it10_combo_compare.py)); start-fixed-effect item values ([`it10_combo_effects.py`](../python/sts2_rl/optim/it10_combo_effects.py)); It-10 macro = PPO fine-tune of the It-08 macro on the frozen It-09 combat with an added Act 3 Boss potential ([`it10_macro_shaping.py`](../python/sts2_rl/optim/it10_macro_shaping.py)). Model sizes unchanged.

## 2. Diagnosis (Causal Interventions)
- **Baseline** (It-09 combat + It-08 macro, pure, 1000 fresh runs): `50` Victories; deaths at Act 3 Boss `329`, Act 2 Boss `244` (Kaiser Crab still loses `52%`).
- **Do combinations carry signal beyond single items?** On held-out starts (split by run), a set transformer over card/relic tokens beats a *converged* per-boss logistic additive model (counts + deck-size density + HP) by only `+0.0014` nats [−0.006, +0.009]. (Against an under-fit SGD additive model the gap looked like `+0.03`: always converge the baseline first.)
- **Single-item values** (linear probability, start fixed effects, every item added ~2,000 times per act, [`combo_item_effects.json`](../experiments/it10_diag/combo_item_effects.json)): at the Act 3 Boss (base `12.8%`) Crossbow `+26.6%`, Lizard Tail `+26.2%`, Demon Form+ `+15.5%`, Sai `+15.0%`, energy relics `~+10%`; most cards `+2…5%`; one smith `+0.8%`, one basic removed `+1.3%`. Relics dominate.
- **Named pairs** ([`combo_pairs_act3.json`](../experiments/it10_diag/combo_pairs_act3.json)): in win-probability space 19 pairs looked "synergistic" (Demon Form + Sai `+9.3%`, Crossbow + Sai `+8.7%`), but at a `12.6%` base two helpful items multiply the odds. On the logit scale:

| Pair type | Result (logit interaction, 95% CI) |
| --- | --- |
| Card + card (18 classic pairs: Strength + multi-hit, Exhaust, Barricade + Body Slam, Rage + Anger …) | none significant (all within ±0.2) |
| Card + relic, positive | Bludgeon + Snecko Eye `+0.27` [+0.13, +0.41], Whirlwind + Crossbow `+0.21`, Feel No Pain + Crossbow / Brimstone `+0.17` |
| Card + relic / relic + relic, negative | Demon Form + Brimstone **`−0.67`** [−0.80, −0.54] (28.8% vs 44.0% predicted), Demon Form + Shuriken `−0.39`, Brimstone + Shuriken `−0.36` |

- **Act 3 Ancient pick, whole runs** ([`ancient_force_act3.json`](../experiments/it10_diag/ancient_force_act3.json)): picking by the Boss-fight table `+0.24%` Victories [−0.6, +1.1]; by a cross-fitted whole-run table `+1.15%` [+0.19, +2.16] per screen. Boss-fight relic values do not transfer (Sai `+15%` in the fight, `−0.7%` forced over whole runs); only Crossbow agrees (`+13%`), and the macro already takes it `80%` of the time.
- **Demon Form, whole runs** ([`force_demonform_it09.json`](../experiments/it10_diag/force_demonform_it09.json), per treated run): taken in Act 1 `+0.8%` Victories (n.s.) but Act 2 clear `−3.8%`; Act 2 `+3.3%` [+0.5, +6.3]; Act 3 **`+9.3%`** [+3.7, +15.7]. Over all runs only `+0.58%` [+0.22, +0.97]: it is offered `0.25` times per run.

## 3. Fixes, Loss & Debugging Diary
### 3.1 Act 3 Boss potential
- `Φ(s) = Φ_It-08(s) + 3 · w_act · [Σ_cards v(kind, upgraded)/k_copy + 0.013 · basics removed + Σ_relics v_relic]`, with `w_act = 0.5` in Acts 1–2 and `1.0` in Act 3; the k-th Strength source counts `1/k` (the measured sub-additivity). Card values are the shrunk Act 3 Boss item effects; relic values (relics arm only) are the whole-run Ancient advantages, never the Boss-fight values.
- Arms: **control** (It-08 potential only, retrained on It-09 combat), **cards**, **relics**; 3 seeds each, 120K steps from the It-08 macro, checkpoint rule `last.pt`.
- **Diary 1 — a hard zero in the take rate is an exploration problem.** All nine models took Demon Form `0` times in `237–268` offers. The It-08 macro gives it `~1.2%` probability (Rupture `0.04%`), so PPO samples it a handful of times in 120K steps and the `+0.23` shaping reward never acts.
- **Diary 2 — the "set model wins" result was an under-fit baseline**, and the "pair synergies" were odds multiplication; both are corrected above.

### 3.2 Dev and confirmation (pure, It-09 combat, paired vs It-08 macro)
| Arm | 1000 dev: ΔVictory (seeds 0/1/2) | 2000 fresh: ΔVictory (seeds 0/1/2) | 2000 fresh: mean ΔAct 2 |
| --- | --- | --- | ---: |
| control | −0.1 / −0.3 / +1.1 | +0.1 / −0.7 / +1.2 | +1.6% |
| **cards** | +1.7 / +0.1 / +1.5 | +0.9 / −0.6 / **+1.9** [+0.7, +3.1] | **+2.9%** |
| relics | +0.2 / +1.4 / +0.9 | +0.1 / +0.5 / +1.5 | +1.8% |

- Selection rule fixed before the confirmation run: if the cards mean beats control, freeze the cards seed with the median dev Victory rate (seed 2). It held (`+0.7` vs `+0.2` Victories, `+2.9` vs `+1.6` Act 2). The effect is small and seed-dependent (seed 1 is negative).

## 4. Benchmarks
### 4.1 Oracle ceiling: deck or combat? ([`it10_oracle_ceiling.py`](../python/sts2_rl/optim/it10_oracle_ceiling.py))
Same real Boss starts and seeds; `perfect` search branches keep the true draw order and RNG (a diagnostic flag in `search_init`, never used for play).

| Play | Act 2 Boss (533 starts) | Act 3 Boss (761 starts) |
| --- | ---: | ---: |
| Pure It-09 | 66.0% | 13.7% |
| Fair heavy search (B6 K24 D48) | — | 23.1% |
| Clairvoyant search (B6, D48) | 82.7% | 28.0% |
| **Clairvoyant, every legal action, rollouts to the end** | **83.2%** | **29.4%** |
| Share of losses the oracle recovers | **half** (34% → 17%) | **under a fifth** (86% → 71%) |

- Lost Act 3 fights still end around round 6 with the Boss at `~225` HP. With these decks the Act 3 Bosses are not winnable by better play within this policy family; the wall is deck building. (The oracle is one-step improvement over policy rollouts, so this is strong evidence, not a proof.) Hidden information itself costs about 5 points (23% fair vs 28% clairvoyant).

### 4.2 Locked 100 blind 3-Act test seeds ([`experiments/it10_final/report.json`](../experiments/it10_final/report.json), run once)
| Arm (It-09 combat) | Act 1 | Act 2 | Victories | Avg Floor | Deck | Relics | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| It-08 Macro (Pure) | 91% | 49% | 5 | 36.93 | 24.05 | 9.99 | — |
| **It-10 Macro (Pure)** | 91% | **59%** (+10% [−1, +22]) | 3 (−2 [−6, +2]) | **38.81** | 25.22 | 10.40 | — |
| It-08 Macro + Elite/Boss Search | 97% | 63% | 6 | 40.07 | 25.78 | 10.74 | 86 ms |
| **It-10 Macro + Elite/Boss Search** | 95% | **65%** | **9** (+3 [−3, +9]) | **40.75** | 25.58 | 10.96 | 89 ms |

- The It-08 rows reproduce It-09's numbers exactly. **Honest read**: `9/100` with search is the best blind result so far and Act 2 reached `59%` pure / `65%` with search, but every Δ CI on 100 runs includes 0; the 2000-run confirmation (`+1.9%` Victories for the frozen seed, `+0.7%` across seeds) is the better estimate.

## 5. ONNX Export Parity
- It-10 Macro ([`experiments/it10_macro_package/model.onnx`](../experiments/it10_macro_package/model.onnx)): `1.09 MB`, `sha256=fe5e484d620e`, `80/80` Top-1 PyTorch↔ONNX, CPU P95 **`0.139 ms`**. Same It-07 tensor spec; source `experiments/it10_macro/cards_from_it08_seed_2/last.pt`. Combat unchanged (`experiments/it09_combat_package`).

## 6. Next Target (Iteration 11): Macro Search & Run-Value Distillation
- **Why the method changes**: pure Victories have been flat at `~5%` for four iterations (It-07 `5`, It-08 `4`, It-09 `5`, It-10 `~5%` on fresh runs) while Act 1/2 kept improving. Every lever this iteration found is real but `< 1` Victory point, the macro is trained on `~1,200` runs (`~60` wins) per iteration, it barely explores (Demon Form `1%`), and long-horizon trade-offs (it enters `0.66` of `1.66` offered Act 1 Elites, the main relic source) are invisible to one-step diagnostics.
- **Plan**: (1) learn a run-value function `V(run state)` from simulated runs (the engine plays `~77` pure runs/s); (2) add rollout search at macro decisions (card picks, path/Elites, rest, shop, Ancient) with `V` at the leaves and measure the search arm alone on dev, as It-02 did for combat; (3) if it helps, distill it into the macro (expert iteration).

---

# Iteration 11 · Macro Search & Run-Value Distillation (Expert Iteration on the Macro)

## 1. Stage Overview: Training Data × Modeling/Algorithm Tech
- **Goal**: pure Victories had been flat at `~5%` for four iterations, and It-10's oracle showed the Act 3 wall is deck building. Change method instead of patching: learn a run-value function, search over macro decisions in fair sampled futures, and distill the search back into the macro policy (expert iteration, the recipe that worked for combat in It-02 → It-09). Combat stays frozen (`experiments/it09_combat_package`); model sizes unchanged.
- **Data**:
  - **Run-value data** ([`it11_value_data.py`](../python/sts2_rl/optim/it11_value_data.py)): `30,000` pure runs (It-09 combat + It-10 macro), every map screen recorded with the macro observation and the run's final outcome: `1,132,796` samples in `410 s`.
  - **Search data** ([`it11_search_data.py`](../python/sts2_rl/optim/it11_search_data.py)): per round `3,000` whole runs played *with* macro search; every searched decision is logged (observation, top-3 candidates, mean leaf score and SE over 12 worlds, policy pick, search pick, whether the network or a fallback rule owns the screen). `~167K–196K` decisions per round, `~12–13%` overridden, `86%` of overrides on network-controlled screens. 7 rounds, 21,000 searched runs.
- **Models**:
  - **Run value `V`** ([`it11_value_model.py`](../python/sts2_rl/optim/it11_value_model.py)): the macro's relic/potion embeddings and state encoder (warm-started from the It-10 macro) + a new 2-output head (P(victory) logit, final floor/55), BCE + MSE, split by run.
  - **Macro search** ([`it11_macro_search.py`](../python/sts2_rl/optim/it11_macro_search.py)): at a macro decision where the policy's top-1 probability is `< 0.9`, try the top `B=3` candidates in `K=12` sampled futures, play `4` floors with the current policies, score the leaf with `V`.
  - **Distillation** ([`it11_distill.py`](../python/sts2_rl/optim/it11_distill.py)): student = previous macro, `loss = w · CE(student, search pick) + β · KL(teacher ‖ student)`, `w = 3` on overrides, `β = 1`, 4 epochs, lr `5e-5`.

## 2. Architecture & Engineering Details
- **Fair macro forks** (bridge ops `run_save` / `run_load` / `run_reseed`, `src/main.rs`): `run_reseed(seed)` replaces everything hidden about the future (combat / `?` / treasure / reward RNG streams, unvisited event and encounter order, relic bags) and keeps what a player can see (deck, relics, HP, gold, the current act's map and Boss). It only works on the map screen; non-map decisions reseed at the next map screen. Same-seed replays from a saved slot are identical; 20/20 reseeds gave distinct first card offers.
- **Common random numbers**: all candidates share the same `K` world seeds, so differences are paired.
- **Override gate**: the search replaces the policy's pick only if the paired mean gain over the 12 worlds exceeds `0.005` **and** `1.5` standard errors. Without the gate a 14-run smoke test overrode `19` decisions per run and lost games (`−4.8` floors); with it, `~4.7` overrides per run.
- **Throughput**: the other session's batched lockstep rollouts and Rust combat features (see the Performance Log) made search `~2.1×` faster with bit-identical results; rounds 3–7 split each `3,000`-run collection over two machines with `--only` shard lists (`~30 min` per round instead of `~3 h`).
- **Parity checks** ([`it11_search_parity.py`](../python/sts2_rl/optim/it11_search_parity.py)): stored search shards were replayed with the current code and compared field by field (observations, candidates, Q, SE, picks, outcomes). Old sequential path vs new batched path, Studio vs MBP: `386 + 410 + 354` decisions, all **bit-identical**.

## 3. Loss, Update Loop & Debugging Diary
### 3.1 Run value
- Held-out (by run) AUC **`0.743`** (Act 1 `0.635`, Act 2 `0.749`, Act 3 `0.815`), Brier `0.0641` vs base `0.0699`, floor R² `0.23`. The It-10 PPO critic on the same samples: AUC `0.47`, i.e. useless as a run value. Best epoch 1 (overfits after).
- Retraining `V` on round-3 policy runs (`V3`) raised AUC on that policy's runs (`0.703` held-out vs `0.679` for `V1`) but **did not improve the search** (600 runs on r3, V3 − V1: Victories `+0.2` [−3.8, +4.3], Act 1 `−2.7` [−5.2, −0.3]); `V1` was kept for all rounds. A better value AUC is not a better search signal.

### 3.2 The decision fork: does macro search help? (420 fresh dev runs, paired, It-10 macro)
| Arm | Act 1 | Act 2 | Victories | Avg floor |
| --- | ---: | ---: | ---: | ---: |
| Pure | 90.5% | 55.5% | 5.0% | 38.35 |
| **Macro search** | 92.9% | **62.6%** (+7.1 [+1.9, +12.1]) | **9.05%** (+4.05 [+1.4, +6.7]) | **39.89** (+1.54) |

### 3.3 Expert-iteration rounds (pure Victory rate on fresh 3000-run sets, paired vs the previous round)
| Round | Searched with | Search runs: Victories | Distilled pure Victories | Δ vs previous [95% CI] | Act 1 (pure) |
| --- | --- | ---: | ---: | --- | ---: |
| 0 | — (It-10 macro) | — | `5.2–6.7%` | — | `~92%` |
| 1 | It-10 macro | 11.2% | 9.2–9.8% | **+4.1** [+3.0, +5.3] (confirmation set) | 92–93% |
| 2 | r1 | 15.0% | 13.0% | **+3.8** [+2.5, +5.2] (confirmation set) | 92% |
| 3 | r2 | 19.8% | 17.1% | **+4.8** [+3.3, +6.3] | 90% |
| 4 | r3 | 23.3% | 20.4% | **+3.2** [+1.5, +4.8] | 89% |
| **5** | r4 | 27.2% | **23.5%** | **+2.7** [+1.1, +4.4] | 86% |
| 6 | r5 | 27.9% | 23.4% | +0.3 [−1.4, +2.0] (plateau) | 86% |
| 7 | r5, leaf floor weight 1.0 | 28.3% | 23.7% | +1.4 [−0.2, +3.1] vs r5 | 86% |

- **Freeze rule** (fixed in advance): stop at the first round whose pure Victory gain is not significant and freeze the previous round → **round 5** (r7 is statistically the same).
- **Diary 1 — half the data looked like failure.** Round 1 distilled on 1,512 runs gave `−0.5` Victories; on all 3,000 runs `+2.8` (dev) / `+4.1` (confirmation). Each run contributes only `~4.7` overrides; the override signal needs volume.
- **Diary 2 — anchoring trades wins for Act 1.** Stronger anchoring (KL `β = 3`) or no override up-weighting kept Act 1 `+1.2` higher but cost `~1.1–1.3` Victory points; up-weighting map/rest screens (`×5–10`) changed nothing. Default settings kept.
- **Diary 3 — the student learns only part of the teacher.** Held-out, the student reproduces `15–29%` of search overrides and changes `~6%` of non-overrides; search on top of the frozen r5 still adds `+6.0` [+2.0, +10.0] Victories. This gap is the main remaining structural limit.
- **Diary 4 — leaf scoring.** On r5 (600 runs), raising the leaf weight of predicted final floor from `0.05` to `1.0` kept Victories (`−0.7` [−4.8, +3.3]) and raised Act 1 by `+4.0` [+1.7, +6.3]; a horizon of 8 floors helped Act 2 (`+4.3`) at `1.75×` the cost. Distilling round 7 with floor weight `1.0` did **not** bring the Act 1 gain into the pure policy.

### 3.4 Weakness profile and causal probes (2000 runs, It-10 vs r5 macro, same seeds; [`profile_r5.json`](../experiments/it11_diag/profile_r5.json))
- **Act 3 Boss** fights: win `13.6% → 44.1%`, still `37%` of r5 deaths; losses leave the Boss at `47%` HP on average (deck power, not misplay).
- **Act 1 got more aggressive**: Elites entered at `83%` of offers (It-10 `41%`); Act 1 Elite deaths `23 → 103`, Act 1 Boss deaths `128 → 171` (fewer potions left: `1.21` vs `1.93`). **Causal check** ([`it11_probe_elite_cap.py`](../python/sts2_rl/optim/it11_probe_elite_cap.py), 4000 runs): banning Act 1 Elites gives Act 1 `+2.4` but Victories **`−3.9`** [−5.1, −2.8]; capping at 1 `−1.3`. The aggression pays for itself. Avoiding Elites below `60%` HP in every act: Victories `+0.4` (n.s.), Act 1/2 `+0.6` each, a possible deployment guardrail.
- **Healing at ≥ 80% HP** with Smith available (`~0.4` per run): forcing Smith instead costs Act 2 `−0.8` [−1.35, −0.27] ([`it11_probe_rest.py`](../python/sts2_rl/optim/it11_probe_rest.py)). Not a bug.
- **Boss awareness** ([`it11_boss_heterogeneity.py`](../python/sts2_rl/optim/it11_boss_heterogeneity.py), It-10 combo data, per-Boss logit with start fixed effects): item values differ by Boss in Act 2 (`128/402` items after BH; cross-Boss rank correlation `0.83–0.93` after removing noise; Lizard Tail `+0.95` logit vs Kaiser Crab, `+0.21` vs Insatiable) and barely in Act 3 (`11/104`, `0.86–0.97`). The macro sees the current Boss (one-hot) but swapping it changes only `1–5%` of its top picks.

## 4. Benchmarks
### 4.1 Locked 100 blind 3-Act test seeds ([`experiments/it11_final/report.json`](../experiments/it11_final/report.json), run once)
| Arm (It-09 combat) | Act 1 | Act 2 | Victories | Avg Floor | Deck | Relics | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| It-10 Macro (Pure) | 91% | 59% | 3 | 38.81 | 25.22 | 10.40 | — |
| **It-11 Macro (Pure)** | 85% (−6 [−14, +2]) | 59% | **15** (**+12** [+4, +20]) | 37.47 | 20.89 | 11.29 | — |
| It-10 Macro + Elite/Boss Search | 95% | 65% | 9 | 40.75 | 25.58 | 10.96 | 86 ms |
| **It-11 Macro + Elite/Boss Search** | 88% | **72%** | **28** (**+19** [+9, +29]) | 40.14 | 21.55 | 12.39 | 83 ms |
| It-11 Macro + **macro** search (pure combat, [`macro_search_test100.json`](../experiments/it11_final/macro_search_test100.json)) | 94% | 62% | 27 | 40.29 | 21.64 | 12.30 | ~18 s / run |

- The It-10 rows reproduce It-10's numbers exactly; the macro-search harness reproduces the It-11 pure row exactly (85% / 59% / 15).
- **First iteration since It-07 whose Victory gain is significant on the 100 locked seeds**: pure `3 → 15`, with combat search `9 → 28`. Decks are smaller (`~21` cards) and carry more relics. Act 1 is a few points lower; the probes above show that this is the cost of taking more Elites, which pays back later.

## 5. ONNX Export Parity
- It-11 Macro ([`experiments/it11_macro_package/model.onnx`](../experiments/it11_macro_package/model.onnx)): `1.09 MB`, `sha256=fd60bfcca914`, `80/80` Top-1 PyTorch↔ONNX (max prob diff `1.5e-6`), CPU P95 **`0.140 ms`**. Same It-07 tensor spec (drop-in replacement); source `experiments/it11_macro/distill_v5_r5/last.pt`. Combat unchanged (`experiments/it09_combat_package`).

## 6. Open questions after It-11
- **Act 3 deck power** is still the largest death cause (`37%` of r5 deaths, Boss left at `~47%` HP).
- **Distillation gap**: search still adds `+6` Victories on top of r5 and the student copies only `~20%` of overrides; further rounds plateau. Closing it likely needs a stronger student (features or capacity), which is a decision about the "no model scaling" rule.
- Cheap follow-ups: Act 2 Boss-specific preparation (Kaiser Crab), gold/potion economy (`~28%` of deaths with ≥ 200 gold unspent), the `< 60%` HP Elite guardrail.

---

# Iteration 12 · Potion swaps and card removal

## Training data and model

Freeze It-09 combat and initialize the macro policy from It-11 round five. Search 3,000 S12SA games. With a full belt the model can decline the new potion or replace one it holds.

## Architecture and updates

The `run-v5-potion-swap` protocol exposes swaps to the macro network. Train for four epochs with triple cross-entropy weight on search overrides. KL anchors relative probabilities among old actions only. Validation agreement reached 80.63% overall and 13.17% on overrides.

## Paired evaluation

On 6,000 paired S12DEV seeds without search, It-11 won 1,333 (22.22%). It-12 won 1,301 (21.68%) with swaps disabled and 1,355 (22.58%) with swaps enabled. Holding weights fixed, swaps added 54 net wins or 0.90 percentage points (95% interval +0.23 to +1.53). The gain over It-11 was only 22 wins and its interval includes zero.

## Replay and diagnosis

Across 1,479 logged Act 1 removal searches where Strike and Defend were legal, 1,471 filled all three slots with Strikes. None compared Strike with Defend. A policy can restrict what its student sees through candidate ranking long after the old reward disappears.

## ONNX export parity

The candidate matched PyTorch’s top choice on 80 of 80 snapshots. Maximum absolute probability error was 9.24 × 10⁻⁷ and CPU P95 was 0.141 ms.

[Training](../experiments/it12_macro/r1/report.json) · [Paired results](../experiments/it12_macro/r1/dev6000.json) · [Removal audit](../experiments/it12_diag/removal_bias.md) · [Manifest](../experiments/it12_macro/r1/pkg/manifest.json)

# Iteration 13 · Exploration on fixed trajectories

## Training data and method

Both arms started from It-11 round 5 and used 3,000 S12SA trajectories. A kept weak and regular encounters separate. B replayed A’s states, sampled distinct alternatives and audited high-confidence decisions.

## Architecture and budget

Both kept the It-12 potion encoder and It-09 combat. Each arm evaluated 829,545 candidates in 12 worlds each, totaling 9,954,540 rollouts.

## Updates and diagnosis

Four epochs used weighted hard-label cross-entropy and KL regularization. In 688 Act 1 comparisons, removing Defend scored above removing Strike 578 times. Search chose Defend 67 times. In independent play B never chose Defend in 3,594 decisions offering both unupgraded cards. These samples cover different states.

## Paired evaluation

On 6,000 S12DEV seeds with swaps enabled and no search, It-12 won 1,355 games (22.58%), A won 1,302 (21.70%) and B won 1,284 (21.40%). B gained 492 wins and lost 510 against A. The difference was −0.30 percentage points (95% CI −1.33 to +0.72). Broader search did not establish a win-rate gain.

## ONNX parity

Each student matched PyTorch’s first choice on 80 of 80 snapshots. Both remain experimental candidates.

[Plan](../experiments/it13_diag/plan.md) · [Coverage](../experiments/it13_data/explore/coverage.json) · [Paired results](../experiments/it13_macro/paired6000.json)

## Soft-target follow-up

Using B’s data, we varied the cross-entropy target for four epochs with the same KL anchor. C used softmax(Q / 0.005), D also weighted candidates by the logged prior raised to 0.1, and E raised the temperature using marginal standard errors. Of 177,524 decisions, 44,834 had a top-two Q gap below 0.000001. Near ties can spread target mass across actions even when search has little evidence for changing the policy.

On 612 Act 1 training screens, C’s target favored removing Defend over Strike 543 times after accounting for identical copies. Including KL in the per-screen optimum reduced that count to 69. On 76 validation screens the mean two-action probability for Defend rose from 9.5% in B to 21.8% in C. Neither ranked it higher on any of those screens.

Across the same 6,000 development seeds, C won 991 games (16.52%), D won 990 (16.50%) and E won 977 (16.28%). The 2, 1 and 3 timeouts respectively counted as losses. All three trailed B by 4.88–5.12 percentage points and never removed Defend when both unupgraded cards were available in Act 1. Each matched PyTorch on 80/80 ONNX snapshots. Keep It-12.

[Paired evaluation](../experiments/it13_macro/soft6000.json) · [Removal diagnostics](../experiments/it13_macro/removal_pairs.json)

## Hard-label KL ablation

F, G and H reused B’s hard labels, It-11 initialization and four epochs. Reducing the KL coefficient from 1 to 0.3, 0.1 and 0 raised agreement on 2,003 search overrides from 14.9% to 20.0%, 22.3% and 23.5%. Rewards accounted for 1,478 of H’s 1,999 changed decisions. Agreement fell in shops, events and map choices.

With hard labels, the number of training screens favoring Defend in the per-screen objective rose from 58 to just 59 out of 612 when KL was removed. Only seven of 76 validation labels chose Defend despite 65 higher Q estimates. H raised its mean two-action probability from 9.5% to 17.0% and still ranked Strike higher on every validation pair.

On the same 6,000 S12DEV seeds, F won 1,224 games (20.40%), G won 1,136 (18.93%) and H won 1,139 (18.98%). Differences from B in percentage points with paired 95% intervals were −1.00 [−2.05, +0.10], −2.47 [−3.57, −1.33] and −2.42 [−3.55, −1.25]. No timeouts occurred. None removed Defend when both unupgraded cards were available in Act 1. Each export matched PyTorch on 80/80 snapshots. Retain It-12.

[Paired evaluation](../experiments/it13_macro/kl6000.json) · [Screen breakdown](../experiments/it13_macro/kl_validation.json) · [Removal diagnostics](../experiments/it13_macro/kl_removal_pairs.json)

# Iteration 14 · Short online KL screen

The original three-round run stopped during B’s first collection. Two students started from B and shared 1,530 runs (94,752 decisions). Both used swap-aware rollouts, frozen It-09 combat and the It-11 leaf value network.

One update used four epochs of weighted hard-label cross-entropy with KL coefficients 1 and 0.3. Both exports matched PyTorch on 80/80 fixed snapshots. This short screen cannot determine whether a weaker anchor recovers over several rounds.

On 3,000 shared development seeds without search, It-12 won 673/3000 (22.43%), B won 673/3000 (22.43%), KL 1 won 624/3000 (20.80%) and KL 0.3 won 605/3000 (20.17%). Retain It-12 and stop this experiment.

[Plan](../experiments/it14_screen/plan.md) · [Results](../experiments/it14_screen/paired.json)

# Iteration 15 · Combat search and potion use

Run the frozen It-12 macro with swaps and It-09 combat on 600 paired development seeds. The macro and combat policies share game state. The combat encoder sees current potions and room type but receives no future Boss ID or per-slot reservation signal.

Pure play won 140 games, Boss search won 182 and Elite plus Boss search won 192. Both searches used three candidates, six worlds, depth 18 and the same HP penalty. Replay each searched encounter from its exact opening state with greedy combat to isolate local effects. No training, loss changes or ONNX exports were required.

In 168 runs, delay the first voluntary Act 3 Elite potion until that fight ends. Among 143 pairs reaching the final Boss in both branches, mean inventory rose from 1.48 to 1.96. Fourteen losses became wins and sixteen wins became losses. This simple delay showed no clear gain. It leaves the value of context-dependent reservations open.

[Design and replays](../experiments/it15_combat/README.md) · [Combat results](../experiments/it15_combat/report.json) · [Reservation probe](../experiments/it15_combat/reserve.json)

# Iteration 16 · F8 arm C, adaptive PPO learning rate

F8 starts from F7 v3 round 363. In F7 rounds 261–360, 86 of 100 updates stopped early at the KL threshold. Only 47.31% of collected decisions entered gradient minibatches. Can smaller updates use more of each rollout while preserving win rate and throughput?

The 10,927,430-parameter policy retains all five value heads, AdamW moments, CPU and CUDA RNG states, the last ten milestone summaries and the strict v3 input checks. The remaining 427 rounds start at F6HUD293376 with 512 games each. There is no new data source. The policy continues to collect fresh trajectories on the existing seed stream.

Arm C uses minibatches of 256 instead of 128. The KL probe grows from 512 to 2,048 states. Checking every 16 instead of 32 optimizer steps keeps the interval at 4,096 decisions. Stop the round’s updates at mean KL ≥ 0.01. Keep one epoch, PPO clipping at 0.2, gradient norm limit 1, γ 0.996, GAE λ 0.95, value weight 0.5, value logit clip 0.25 and entropy coefficient 0.

Start AdamW at 4e-6 and clamp the rate to [1e-6, 8e-6]. Usage is optimized decisions divided by collected decisions. Every five rounds use the window medians. Below 40% usage multiply by 0.85. From 40% to below 70% multiply by 0.95. At ≥95% with median KL < 0.007 multiply by 1.10. Otherwise hold. A single KL > 0.015 takes precedence, multiplying the next rate by 0.80 and clearing the window. Resume from the saved optimizer and round history.

All 60 fixed development episode summaries matched at the handoff (30 wins). F8 R1 won 220/512 training games and 27/60 development games. All 204,632 decisions passed validation and entered the update. KL ended at 0.00650 after 800 steps. The update took 58.6 seconds and 99.6% of gradient norms exceeded 1 before clipping. Compare usage, time per round and fixed-seed wins together. One round cannot establish an improvement. No new ONNX export or parity result is available yet.
