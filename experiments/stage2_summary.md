# Stage 2 Complex Combat Training and Evaluation Report

## 1. Data & Architecture Overview
- **Card / Relic / Potion Pool**: All 85 single-player Ironclad cards (with upgrades & status/curse cards), 126 relics, 48 potions, mid-combat `Status::Decision` choice prompts, and random chipped-HP starts.
- **Encounters & Split**: All 22 Act 1 Overgrowth encounters (17 seen: 13 Normal + 2 Elite + 2 Boss; 5 held-out unseen: 3 Normal + 1 Elite `BYRDONIS_ELITE` + 1 Boss `VANTOM_BOSS`).
- **Architecture**: `SetCandidateActorCritic` (344K parameters) — shared Card/Relic/Potion embeddings + DeepSets set pooling + 2-head masked enemy self-attention + cross-candidate context scoring + strict `-1e9` masking.

## 2. 500-Fight Blind Test Set (`test`: 200 Normal + 150 Elite + 150 Boss)

| Policy | Overall Win | Normal | Elite | Boss | Win HP Loss | Avg Potions | vs Heuristic ΔWin (95% CI) | vs Heuristic Mutual-Win ΔHP Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Stage2 Random | **25.4%** | 53.5% | 8.7% | 4.7% | 27.76 | 1.31 | -43.8% [-48.2%, -39.4%] | +17.13 [+14.46, +19.83] |
| Stage2 Heuristic | **69.2%** | 89.5% | 68.7% | 42.7% | 20.53 | 1.17 | +0.0% [+0.0%, +0.0%] | +0.00 [+0.00, +0.00] |
| Stage2 PPO sparse (s=0) | **88.2%** | 99.0% | 91.3% | 70.7% | 20.77 | 1.32 | +19.0% [+15.4%, +22.8%] | -3.24 [-4.77, -1.79] |
| Stage2 PPO hp_penalty (s=0) | **84.8%** | 99.5% | 86.7% | 63.3% | 18.96 | 1.32 | +15.6% [+12.2%, +19.2%] | -3.73 [-5.28, -2.24] |
| Stage2 PPO hp_penalty (s=1) | **89.8%** | 98.5% | 92.0% | 76.0% | 19.76 | 1.30 | +20.6% [+16.8%, +24.4%] | -4.41 [-5.98, -2.88] |
| Stage2 PPO hp_penalty (s=2) | **90.4%** | 99.0% | 92.7% | 76.7% | 20.44 | 1.34 | +21.2% [+17.6%, +25.0%] | -4.04 [-5.63, -2.49] |

## 3. Unseen-Encounter Generalization (300 Fights: 3 Unseen Normal + `BYRDONIS_ELITE` + `VANTOM_BOSS`)

| Policy | Unseen Overall | Unseen Normal | Unseen Elite (`BYRDONIS`) | Unseen Boss (`VANTOM`) | Win HP Loss | vs Heuristic ΔWin (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Stage2 Random | 40.3% | 59.4% | 21.7% | 1.7% | 24.95 | -42.0% [-47.7%, -36.3%] |
| Stage2 Heuristic | 82.3% | 95.0% | 70.0% | 56.7% | 17.67 | +0.0% [+0.0%, +0.0%] |
| Stage2 PPO sparse (s=0) | **93.7%** | 100.0% | 93.3% | 75.0% | 16.80 | +11.3% [+7.7%, +15.3%] |
| Stage2 PPO hp_penalty (s=0) | **89.3%** | 100.0% | 93.3% | 53.3% | 15.70 | +7.0% [+2.7%, +11.3%] |
| Stage2 PPO hp_penalty (s=1) | **91.3%** | 100.0% | 95.0% | 61.7% | 15.62 | +9.0% [+5.0%, +13.0%] |
| Stage2 PPO hp_penalty (s=2) | **93.3%** | 100.0% | 98.3% | 68.3% | 16.09 | +11.0% [+7.0%, +15.0%] |

## 4. Per-Encounter Breakdown for Dev-Selected Model (`stage2_ppo_sparse_s0`, 500 Test Fights)

| Encounter | Fights | Random | Heuristic | Best Stage 2 PPO |
| --- | ---: | ---: | ---: | ---: |
| `BYGONE_EFFIGY_ELITE` | 75 | 6.7% | 61.3% | **88.0%** |
| `CEREMONIAL_BEAST_BOSS` | 75 | 8.0% | 54.7% | **77.3%** |
| `CUBEX_CONSTRUCT_NORMAL` | 16 | 43.8% | 100.0% | **100.0%** |
| `FLYCONID_NORMAL` | 16 | 31.2% | 93.8% | **100.0%** |
| `FOGMOG_NORMAL` | 15 | 26.7% | 66.7% | **86.7%** |
| `FUZZY_WURM_CRAWLER_WEAK` | 16 | 87.5% | 100.0% | **100.0%** |
| `INKLETS_NORMAL` | 15 | 73.3% | 100.0% | **100.0%** |
| `MAWLER_NORMAL` | 15 | 66.7% | 100.0% | **100.0%** |
| `NIBBITS_NORMAL` | 15 | 40.0% | 73.3% | **100.0%** |
| `NIBBITS_WEAK` | 16 | 100.0% | 93.8% | **100.0%** |
| `OVERGROWTH_CRAWLERS` | 15 | 13.3% | 40.0% | **100.0%** |
| `PHROG_PARASITE_ELITE` | 75 | 10.7% | 76.0% | **94.7%** |
| `RUBY_RAIDERS_NORMAL` | 15 | 13.3% | 93.3% | **100.0%** |
| `SHRINKER_BEETLE_WEAK` | 16 | 87.5% | 100.0% | **100.0%** |
| `SLIMES_NORMAL` | 15 | 40.0% | 100.0% | **100.0%** |
| `THE_KIN_BOSS` | 75 | 1.3% | 30.7% | **64.0%** |
| `VINE_SHAMBLER_NORMAL` | 15 | 66.7% | 100.0% | **100.0%** |
