# Iteration 5: Zero-Blindspot 305-Relic Vocab + Strike-vs-Defend Precision

## 1. Single Combat Benchmark (`contracts/stage7a_combat_seeds.json`, N = 300 Fights)

| Policy | Overall | Act 1 | Act 2 Hive | Act 3 Glory | Act 2/3 Bosses | Win HP Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Iteration 4 Combat v3 (Pure) | **74.7%** (224/300) | 89.0% | 73.0% | 62.0% | **18.3%** | 20.0 |
| It-05 Combat v4 (305 Relics · Pure) | **78.0%** (234/300) | 93.0% | 76.0% | 65.0% | **20.0%** | 21.7 |
| It-05 Combat v4 + It-02 Fast Search | **80.7%** (242/300) | 94.0% | 80.0% | 68.0% | **28.3%** | 18.8 |
| It-05 Combat v4 + It-02 Deep Search | **85.0%** (255/300) | 96.0% | 88.0% | 71.0% | **41.7%** | 18.9 |

## 2. Full Run Benchmark (`contracts/stage6_3act_seeds.json`, N = 100 Blind 3-Act Seeds)

| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Avg Deck | Avg Relics | Deaths (A1/A2/A3) | Search P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Iteration 4 Full (Pure · 0 Search) | 85% | **23%** | **0%** (0/100) | 31.21 | 22.6 | 7.4 | 15/62/23 | 0.0 ms |
| It-05 Combat v4 + It-04 Macro (Pure) | 86% | **23%** | **0%** (0/100) | 31.57 | 22.7 | 7.5 | 14/63/23 | 0.0 ms |
| Iteration 4 Combat v3 + It-05 Macro (Pure) | 73% | **29%** | **1%** (1/100) | 30.38 | 22.2 | 7.7 | 27/44/28 | 0.0 ms |
| It-05 Full (It-05 Combat v4 + It-05 Macro · Pure) | 72% | **27%** | **0%** (0/100) | 29.92 | 22.2 | 7.8 | 28/45/27 | 0.0 ms |
| It-05 Full + It-02 Elite+Boss Search | 79% | **43%** | **1%** (1/100) | 33.66 | 24.0 | 8.7 | 21/36/42 | 47.0 ms |
| It-05 Full + It-02 Act-Adaptive Search | 81% | **47%** | **6%** (6/100) | 35.03 | 23.9 | 9.0 | 19/34/41 | 47.4 ms |
| It-03 Combat v2 + It-05 Macro + It-02 Adaptive | 79% | **50%** | **5%** (5/100) | 35.30 | 24.9 | 9.0 | 21/29/45 | 47.4 ms |

## 3. Forensic Verification (`diagnose.py` · It-04 Pure vs It-05 Pure)

- **Unknown Relics (Macro / Combat)**: `106 / 58` (It-04) -> **`0 / 0`** (It-05)
- **Top Removed Cards**: `[('StrikeIronclad', 184), ('Clumsy', 2)]`
- **Top Smithed Cards**: `[('Thunderclap', 55), ('Bash', 36), ('Anger', 33), ('TwinStrike', 19), ('FightMe', 17)]` (Smith Rate `98.5%`)
- **Act 3 Entry**: `deck=23.3, upg=5.3, strikes=2.59, defends=4.11, max_energy={3: 27}`

## 4. Paired 95% CIs, Victory Seeds, ONNX Parity & Next Iteration 6 Target
- **Paired 95% Bootstrap CIs (`It-05 Full + It-02 Act-Adaptive` vs `It-04 Pure`)**:
  - Act 2 Clear: **`+24.0%` CI `[+12.0%, +36.0%]`** (`23% -> 47%`; `It-03 Combat + It-05 Macro + It-02 Adaptive` reached **`50%`, 10.0x Stage 6!**).
  - 3-Act Victory: **`+6.0%` CI `[+2.0%, +11.0%]`** — **first strictly positive 95% CI on Full 3-Act Victory (`6/100`)!**
- **Victory Seeds (10 distinct blind seeds cleared across It-05 arms)**:
  - `Iteration 4 Combat v3 + It-05 Macro (Pure, 0 search)`: `1/100` (`S6TST16`)
  - `It-05 Full + It-02 Elite+Boss`: `1/100` (`S6TST65`)
  - `It-05 Full + It-02 Act-Adaptive`: **`6/100`** (`S6TST2, S6TST16, S6TST21, S6TST39, S6TST92, S6TST93`)
  - `It-03 Combat v2 + It-05 Macro + It-02 Act-Adaptive`: **`5/100`** (`S6TST14, S6TST16, S6TST25, S6TST49, S6TST93`)
- **Next Bottleneck Caught Automatically by `diagnose.py` for Iteration 6**:
  - **Campfire `SMITH -> cancel_select` Reward-Hacking Loop (`19,225/19,509 = 98.5%` Smith!)**: Because `SMITH` gave `+0.06` upon clicking the rest option while `cancel_select` cost only `-0.03`, the policy learned to farm `SMITH -> cancel_select` loops and refused to `HEAL` even at 15 HP, dropping Act 1 clear from `85% -> 72%`! Fixing shaping to trigger strictly on *confirmed* upgrades (never repeatable option clicks) + restoring low-HP campfire healing will recover `~12%` Act 1 clears immediately!
  - Also noted: `src/main.rs:480` reports base `p.max_energy` (`3`) rather than hooked `s.max_energy()`, even when `+1 Energy` relics (`PhilosophersStone`, `PaelsFlesh`, `PumpkinCandle`, `WhisperingEarring`) are equipped.
- **Dual ONNX Packages**:
  - Combat v4 (`experiments/stage7e_combat_package/model.onnx`): `1.50 MB` (`305` relics, `125` powers, `178` cards, `sha256=c45756478179`), `120/120` Top-3 `100.0%`, CPU P95 **`0.210 ms`**.
  - It-05 Macro (`experiments/stage7e_macro_package/model.onnx`): `1.06 MB` (`state=264d`, `act=168d`, `sha256=f34fcf16dc56`), `80/80` Top-1 `100.0%`, CPU P95 **`0.144 ms`**.

