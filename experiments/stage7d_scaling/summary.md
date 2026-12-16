# Iteration 4: Late-Game Scaling, Deck Discipline & Act 2/3 Boss Mastery

## 1. Single Combat Benchmark (`contracts/stage7a_combat_seeds.json`, N = 300 Fights)

| Policy | Overall | Act 1 | Act 2 Hive | Act 3 Glory | Act 2/3 Bosses | Win HP Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Iteration 3 Combat v2 (Pure) | **73.7%** (221/300) | 88.0% | 73.0% | 60.0% | **18.3%** | 21.5 |
| Iteration 4 Combat v3 (Boss-Focused · Pure) | **74.7%** (224/300) | 89.0% | 73.0% | 62.0% | **18.3%** | 20.0 |
| Iteration 4 Combat v3 + It-02 Fast Search | **81.0%** (243/300) | 93.0% | 82.0% | 68.0% | **33.3%** | 19.4 |
| Iteration 4 Combat v3 + It-02 Deep Search | **84.0%** (252/300) | 93.0% | 85.0% | 74.0% | **38.3%** | 20.1 |

## 2. Full Run Benchmark (`contracts/stage6_3act_seeds.json`, N = 100 Blind 3-Act Seeds)

| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Avg Deck | Avg Relics | Deaths (A1/A2/A3) | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Iteration 3 Full (Pure · 0 Search) | 88% | **17%** | **0%** (0/100) | 30.75 | 30.6 | 7.7 | 12/71/17 | 0.0 ms |
| Iteration 4 Combat v3 + It-03 Macro (Pure) | 88% | **21%** | **1%** (1/100) | 31.05 | 29.4 | 7.8 | 12/67/20 | 0.0 ms |
| Iteration 3 Combat v2 + It-04 Macro (Pure) | 87% | **24%** | **0%** (0/100) | 31.99 | 22.9 | 7.5 | 13/63/24 | 0.0 ms |
| Iteration 4 Full (Combat v3 + It-04 Macro · Pure) | 85% | **23%** | **0%** (0/100) | 31.21 | 22.6 | 7.4 | 15/62/23 | 0.0 ms |
| Iteration 4 Full + It-02 Elite+Boss Search | 89% | **40%** | **4%** (4/100) | 34.44 | 25.3 | 8.3 | 11/49/36 | 47.7 ms |
| Iteration 4 Full + It-02 Act-Adaptive Search | 91% | **44%** | **1%** (1/100) | 36.13 | 26.6 | 8.6 | 9/47/43 | 48.2 ms |
| Iteration 3 Combat + It-04 Macro + It-02 Act-Adaptive | 88% | **45%** | **4%** (4/100) | 35.85 | 25.6 | 8.5 | 12/43/41 | 48.1 ms |

## 3. Deck-Discipline X-Ray (Before It-03 Pure vs After It-04 Pure, N = 100 Blind Runs)

| Metric | Iteration 3 Pure | Iteration 4 Pure |
| --- | ---: | ---: |
| Campfire Smith Rate | 0/534 (0.0%) | **214/568 (37.7%)** |
| Shop Card Removals (100 runs) | 4 | **197** |
| Card Reward Pick Rate | 73.2% | **59.0%** |
| Act 3 Entry Avg Deck / Upgrades / Strikes | 30.1 / 2.8 / 4.53 | **23.3 / 4.8 / 5.00** |

## 4. Key RL Lessons, Paired CIs & ONNX Export Parity
- **Paired 95% Bootstrap CIs**:
  - Single Combat (`It-04 + It-02 Deep Search` vs `It-03 Pure`): **`+10.3%` CI `[+7.0%, +14.0%]`** (`84.0%`, Act 3 Glory `74.0%`, Act 2/3 Bosses `18.3% -> 38.3%`).
  - Full Run Act 2 Clear (`It-04 + It-02 Act-Adaptive` vs `It-03 Pure`): **`+27.0%` CI `[+17.0%, +37.0%]`** (`17% -> 44%`; `It-03 Combat + It-04 Macro + It-02 Act-Adaptive` reached **`45%`**, **9.0x Stage 6**!).
- **Victory Seeds**:
  - First-ever Pure-Neural (0 ms search) Full-RL 3-Act Victory: `It-04 Combat v3 + It-03 Macro (Pure)` -> `S6TST70` (`1/100`).
  - `It-04 Full + It-02 Elite+Boss Search` (`4/100`): `S6TST30`, `S6TST35`, `S6TST80`, `S6TST87`.
  - `It-03 Combat + It-04 Macro + It-02 Act-Adaptive` (`4/100`): `S6TST16`, `S6TST71`, `S6TST80`, `S6TST88`.
- **Why Did It-03 Collapse to 100% Campfire `HEAL` (Even When `SMITH` Was Theoretically Learnable)?**
  1. *Short-Term SNR vs Delayed Variance*: `HEAL` gives immediate +24 HP survival in the very next 2 floors, whereas `SMITH` yields 0 immediate HP, requires a secondary `card_select` screen, and spreads its payoff across 15–30 noisy future fights.
  2. *On-Policy Exploration Lock-In*: Early PPO quickly pushed `P(HEAL) -> 99.9%`; once entropy annealed, On-Policy rollouts stopped sampling `SMITH` altogether and never saw counterexamples even at full HP.
  3. *Feature Aliasing (`heal_amount = 0.30` even at full HP)*: Without explicit `effective_heal = min(heal_amount, max_hp - hp)` and `wasted_heal`, the network could not easily distinguish a life-saving heal from a 0-HP wasted heal.
  - Exposing `effective_heal` / `wasted_heal` + Net2Wider transfer + small anti-collapse exploration nudges immediately lifted Smithing **`0.0% -> 37.7%`** and Shop Removals **`4 -> 197 (49x)`**! (Conversely, `scratch s=1` collapsed under shaping without a pre-trained survival foundation, underscoring the value of Net2Wider warm-start.)
- **Dual ONNX Packages**:
  - Combat v3 (`experiments/stage7d_combat_package/model.onnx`): `1.46 MB` (`sha256=ebaf8a9142db`), `120/120` Top-3 `100.0%`, CPU P95 **`0.212 ms`**.
  - Deck-Discipline Macro (`experiments/stage7d_macro_package/model.onnx`): `973 KB` (`sha256=07608db522b6`), `80/80` Top-1 `100.0%`, CPU P95 **`0.154 ms`**.

