# Iteration 3: `?` Event Semantics + Act 2/3 Boss & Late-Game Power Vocabulary

## 1. Single Combat Benchmark (`contracts/stage7a_combat_seeds.json`, N = 300 Fights)

| Policy | Overall | Act 1 (Overgrowth) | Act 2 (Hive) | Act 3 (Glory) | Win HP Loss | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 4 Combat (39 powers · Pure) | **73.0%** (219/300) | 88.0% | 70.0% | 61.0% | 22.2 | 0.6 ms |
| Iteration 1 Combat (39 powers · Pure) | **74.7%** (224/300) | 89.0% | 75.0% | 60.0% | 22.4 | 0.6 ms |
| Iteration 3 Combat v2 (103 powers · Pure) | **73.7%** (221/300) | 88.0% | 73.0% | 60.0% | 21.5 | 0.6 ms |
| Iteration 3 Combat v2 + It-02 Fast Search | **81.3%** (244/300) | 93.0% | 83.0% | 68.0% | 20.2 | 33.5 ms |
| Iteration 3 Combat v2 + It-02 Deep Search | **81.7%** (245/300) | 95.0% | 82.0% | 68.0% | 18.5 | 73.4 ms |

- Paired Bootstrap Δ (`It-03 Pure` vs `It-01 Pure`): `-1.0%` CI `[-4.3%, +2.0%]`
- Paired Bootstrap Δ (`It-03 + It-02 Deep Search` vs `It-01 Pure`): `+7.0%` CI `[+3.3%, +10.7%]`

## 2. Full Run Benchmark (`contracts/stage6_3act_seeds.json`, N = 100 Blind 3-Act Seeds)

| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Avg Deck | Avg Relics | Deaths (A1/A2/A3) | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 6 Baseline (S4 Combat + S6 Macro) | 70% | **5%** | **0%** (0/100) | 24.52 | 24.7 | 5.9 | 30/65/5 | 0.0 ms |
| Iteration 1 Combat + S6 Macro (Pure) | 71% | **5%** | **0%** (0/100) | 24.83 | 24.8 | 6.0 | 29/66/5 | 0.0 ms |
| Iteration 3 Combat v2 + S6 Macro (Pure) | 70% | **11%** | **0%** (0/100) | 25.35 | 25.0 | 6.1 | 30/59/11 | 0.0 ms |
| Iteration 3 Combat v2 + It-03 Semantic Macro (Pure) | 88% | **17%** | **0%** (0/100) | 30.75 | 30.6 | 7.7 | 12/71/17 | 0.0 ms |
| Iteration 3 Full + It-02 Elite+Boss Search | 91% | **24%** | **1%** (1/100) | 31.77 | 30.5 | 8.0 | 9/67/23 | 47.8 ms |
| Iteration 3 Full + It-02 Act-Adaptive Search | 93% | **29%** | **2%** (2/100) | 33.58 | 33.0 | 8.3 | 7/64/27 | 48.2 ms |

- Paired Bootstrap Δ Act 2 Clear (`It-03 Pure` vs `It-01 Pure`): `+12.0%` CI `[+4.0%, +21.0%]`
- Paired Bootstrap Δ Act 2 Clear (`It-03 + It-02 Act-Adaptive` vs `It-01 Pure`): `+24.0%` CI `[+15.0%, +34.0%]`

## 3. `?` Event Behavioral Audit (Stage 6 Blind Index vs Iteration 3 Semantic Encoder)

| Event ID | Stage 6 Top Choice | Iteration 3 Semantic Top Choice | Shifted? |
| --- | --- | --- | --- |
| `TabletOfTruth` | `[0] DECIPHER` (100%, n=70) | `[1] SMASH` (100%, n=14) | YES |
| `FakeMerchant` | `[0] BUY` (100%, n=20) | `[1] BUY` (43%, n=30) | YES |
| `BrainLeech` | `[0] SHARE_KNOWLEDGE` (100%, n=22) | `[1] RIP` (100%, n=26) | YES |
| `AromaOfChaos` | `[0] LET_GO` (100%, n=16) | `[1] MAINTAIN_CONTROL` (100%, n=17) | YES |
| `SapphireSeed` | `[0] EAT` (100%, n=16) | `[1] PLANT` (100%, n=17) | YES |
| `ThisOrThat` | `[0] PLAIN` (100%, n=14) | `[1] ORNATE` (100%, n=19) | YES |
| `TheLegendsWereTrue` | `[0] NAB_THE_MAP` (100%, n=15) | `[1] SLOWLY_FIND_AN_EXIT` (100%, n=16) | YES |
| `SunkenStatue` | `[0] GRAB_SWORD` (100%, n=13) | `[1] DIVE_INTO_WATER` (100%, n=17) | YES |
| `WoodCarvings` | `[0] BIRD` (100%, n=14) | `[1] SNAKE` (100%, n=14) | YES |
| `ColossalFlower` | `[0] EXTRACT_CURRENT_PRIZE` (100%, n=7) | `[1] REACH_DEEPER` (50%, n=20) | YES |
| `JungleMazeAdventure` | `[0] SOLO_QUEST` (100%, n=13) | `[1] JOIN_FORCES` (100%, n=13) | YES |
| `Symbiote` | `[0] APPROACH` (100%, n=11) | `[1] KILL_WITH_FIRE` (100%, n=13) | YES |
| `TheFutureOfPotions` | `[0] POTION` (100%, n=9) | `[1] POTION` (100%, n=11) | YES |
| `MorphicGrove` | `[0] GROUP` (100%, n=9) | `[1] LONER` (100%, n=10) | YES |
| `PotionCourier` | `[0] GRAB` (100%, n=8) | `[1] RANSACK` (100%, n=11) | YES |

### Option-Index Diversity & Dynamic State-Dependent Event Choices
- **Stage 6 Blind Macro (index-only encoding)**: Clicked Button `[0]` **`502 / 502` times (`100.0%`)** across all 46 events (`0` clicks on `[1]`, `[2]`, or `[3]`) — classic policy collapse under unobservable button semantics (e.g., repeatedly clicking `[0] DECIPHER` 70 times on `TabletOfTruth`).
- **Iteration 3 Semantic Macro (`event_id` + option hashes + 12 semantic flags)**: Broke the Button-0 collapse completely across 551 decisions: **`[0]`: 221 (40.1%) · `[1]`: 292 (53.0%) · `[2]`: 35 (6.4%) · `[3]`: 3 (0.5%)**, preferring `[0]` on 17 events, `[1]` on 28 events, `[2]` on 1 event, and making **state-dependent dynamic choices** inside `ColossalFlower` (`REACH_DEEPER` 10× vs `EXTRACT_CURRENT_PRIZE` 10×), `SelfHelpBook` (`READ_THE_BACK` 19× vs `READ_ENTIRE_BOOK` 12×), `Trial` (`REJECT` 3× vs `ACCEPT` 3×), `WelcomeToWongos` (`BARGAIN_BIN` 3× vs `MYSTERY_BOX` 2×), and `FakeMerchant` (all 4 slots).

## 4. ONNX Export Parity & CPU Latency
- **Combat v2 (`experiments/stage7c_combat_package/model.onnx`)**: `1.46 MB` (`103` powers, `137` cards, `sha256=e3cb8d32366a`), `120/120` Top-1 & Top-3 `100.0%` match (`max_prob_diff=4.47e-7`), CPU P95 **`0.206 ms`**.
- **Semantic Macro (`experiments/stage7c_macro_package/model.onnx`)**: `962 KB` (`state_dim=179`, `action_feat_dim=156`, `sha256=affe89b535ee`), `80/80` Top-1 `100.0%` match (`max_prob_diff=3.87e-7`), CPU P95 **`0.155 ms`**.

