# M1 & M2 Training and Evaluation Report (Stage 1)

## 1. Protocol & Evaluation Split
- **Scope**: Ironclad, Ascension 0, Act 1 Overgrowth normal encounters (16 total: 13 in train/dev/test, 3 held-out unseen encounters).
- **Disjoint Seeds**: `train` `[10000, 1000000)`, `dev` 200 fights (`1000–1199`), `test` 500 fights (`2000–2499`), `unseen_encounters` 300 fights (`3000–3299`).
- **Model**: `CandidateActorCritic` (~50K-param MLP scoring each candidate from state + candidate features; padded slots masked with `-1e9` before softmax; value head reads state only).

## 2. Main 500-Fight Blind Test Table (`test`)

| Policy | Win Rate | Death Rate | Trunc Rate | Avg HP Loss (Wins) | Avg Decisions | vs Random ΔWin (95% CI) | vs Heuristic ΔWin (95% CI) | vs Heuristic Mutual-Win ΔHP Loss (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Random Legal | 48.0% | 52.0% | 0.0% | 41.83 | 22.9 | +0.0% [+0.0%, +0.0%] | -22.0% [-26.2%, -17.6%] | +26.03 [+23.86, +28.19] |
| Heuristic (Lethal + Block) | 70.0% | 30.0% | 0.0% | 25.33 | 32.8 | +22.0% [+17.6%, +26.2%] | +0.0% [+0.0%, +0.0%] | +0.00 [+0.00, +0.00] |
| SB3 MaskablePPO (ref) | 99.8% | 0.2% | 0.0% | 28.07 | 15.4 | +51.8% [+47.4%, +56.2%] | +29.8% [+25.8%, +33.8%] | -2.31 [-3.84, -0.81] |
| PPO sparse (seed 0) | 100.0% | 0.0% | 0.0% | 22.54 | 14.6 | +52.0% [+47.6%, +56.4%] | +30.0% [+26.2%, +34.0%] | -5.95 [-7.61, -4.36] |
| PPO sparse (seed 1) | 100.0% | 0.0% | 0.0% | 22.03 | 14.8 | +52.0% [+47.6%, +56.4%] | +30.0% [+26.2%, +34.0%] | -6.74 [-8.46, -5.06] |
| PPO sparse (seed 2) | 100.0% | 0.0% | 0.0% | 22.32 | 14.9 | +52.0% [+47.6%, +56.4%] | +30.0% [+26.2%, +34.0%] | -6.54 [-8.24, -4.91] |
| PPO hp_penalty (seed 0) | 100.0% | 0.0% | 0.0% | 20.14 | 15.0 | +52.0% [+47.6%, +56.4%] | +30.0% [+26.2%, +34.0%] | -8.35 [-10.04, -6.69] |
| PPO hp_penalty (seed 1) | 100.0% | 0.0% | 0.0% | 19.27 | 15.4 | +52.0% [+47.6%, +56.4%] | +30.0% [+26.2%, +34.0%] | -9.33 [-11.01, -7.69] |
| PPO hp_penalty (seed 2) | 100.0% | 0.0% | 0.0% | 18.89 | 16.0 | +52.0% [+47.6%, +56.4%] | +30.0% [+26.2%, +34.0%] | -9.81 [-11.42, -8.24] |

## 3. 3-Seed Summary & Reward Ablation (`sparse` vs `hp_penalty`)

| Config | 3-Seed Test Win (mean±std) | 3-Seed Win HP Loss | 3-Seed Avg Steps | 3-Seed Dev Win | 3-Seed Unseen Win |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO `sparse` | 100.0% ± 0.0% | 22.29 | 14.8 | 100.0% | 100.0% |
| PPO `hp_penalty` | 100.0% ± 0.0% | 19.43 | 15.4 | 100.0% | 100.0% |

Paired ablation (`hp_penalty` minus `sparse`, same seed across 500 blind test fights):

- seed 0: ΔWin `+0.0% [+0.0%, +0.0%]` | Mutual-Win ΔHP Loss `-2.40 [-2.96, -1.84]` | ΔSteps `+0.39 [+0.27, +0.51]`
- seed 1: ΔWin `+0.0% [+0.0%, +0.0%]` | Mutual-Win ΔHP Loss `-2.76 [-3.27, -2.24]` | ΔSteps `+0.55 [+0.38, +0.72]`
- seed 2: ΔWin `+0.0% [+0.0%, +0.0%]` | Mutual-Win ΔHP Loss `-3.42 [-4.03, -2.82]` | ΔSteps `+1.03 [+0.80, +1.26]`

## 4. Unseen-Encounter Generalization (300 Fights: `SLIMES_WEAK` / `SLITHERING_STRANGLER` / `SNAPPING_JAXFRUIT`)

| Policy | Unseen Win Rate | Avg HP Loss (Wins) | Avg Decisions | vs Heuristic ΔWin (95% CI) |
| --- | ---: | ---: | ---: | --- |
| Random Legal | 42.3% | 35.52 | 22.3 | -20.3% [-25.7%, -15.0%] |
| Heuristic (Lethal + Block) | 62.7% | 27.96 | 31.4 | +0.0% [+0.0%, +0.0%] |
| SB3 MaskablePPO (ref) | 100.0% | 27.12 | 16.0 | +37.3% [+31.7%, +42.7%] |
| PPO sparse (seed 0) | 100.0% | 22.70 | 15.7 | +37.3% [+31.7%, +42.7%] |
| PPO sparse (seed 1) | 100.0% | 21.77 | 15.8 | +37.3% [+31.7%, +42.7%] |
| PPO sparse (seed 2) | 100.0% | 21.91 | 16.0 | +37.3% [+31.7%, +42.7%] |
| PPO hp_penalty (seed 0) | 100.0% | 21.57 | 15.8 | +37.3% [+31.7%, +42.7%] |
| PPO hp_penalty (seed 1) | 100.0% | 21.32 | 16.3 | +37.3% [+31.7%, +42.7%] |
| PPO hp_penalty (seed 2) | 100.0% | 21.14 | 16.9 | +37.3% [+31.7%, +42.7%] |

## 5. Per-Encounter Breakdown for Dev-Selected Best Model (`ppo_hp_penalty_seed1`, 500 Test Fights)

| Encounter | Fights | Random Win | Heuristic Win (HP Loss) | Best PPO Win (HP Loss) |
| --- | ---: | ---: | ---: | ---: |
| `CUBEX_CONSTRUCT_NORMAL` | 39 | 25.6% | 71.8% (50.9) | **100.0%** (20.6) |
| `FLYCONID_NORMAL` | 39 | 17.9% | 82.1% (51.5) | **100.0%** (25.2) |
| `FOGMOG_NORMAL` | 39 | 10.3% | 0.0% (-) | **100.0%** (18.8) |
| `FUZZY_WURM_CRAWLER_WEAK` | 39 | 92.3% | 100.0% (0.1) | **100.0%** (1.9) |
| `INKLETS_NORMAL` | 38 | 94.7% | 100.0% (13.8) | **100.0%** (17.5) |
| `MAWLER_NORMAL` | 38 | 81.6% | 100.0% (25.9) | **100.0%** (20.7) |
| `NIBBITS_NORMAL` | 38 | 7.9% | 15.8% (63.3) | **100.0%** (25.0) |
| `NIBBITS_WEAK` | 39 | 94.9% | 100.0% (2.0) | **100.0%** (4.7) |
| `OVERGROWTH_CRAWLERS` | 38 | 0.0% | 0.0% (-) | **100.0%** (33.2) |
| `RUBY_RAIDERS_NORMAL` | 38 | 21.1% | 42.1% (65.3) | **100.0%** (35.4) |
| `SHRINKER_BEETLE_WEAK` | 39 | 100.0% | 100.0% (1.9) | **100.0%** (2.8) |
| `SLIMES_NORMAL` | 38 | 21.1% | 97.4% (42.4) | **100.0%** (21.2) |
| `VINE_SHAMBLER_NORMAL` | 38 | 55.3% | 100.0% (29.9) | **100.0%** (24.7) |
