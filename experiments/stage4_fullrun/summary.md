# Stage 4 Full-Run Act 1 Benchmark (test, N=140 seeds, Ironclad A0)

All arms share the exact same deterministic `HeuristicMacroPolicy` and identical seed list (`contracts/stage4_seeds.json`).

| Combat Policy | Act 1 Clear | Avg Floor | Boss Reach | Boss Conv | HP @ Boss | Potions @ Boss | Potions (Mon / E+B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Combat | **0.0%** (0/140) | 5.04 | 0.0% | 0.0% | 0.0 | 0.00 | 1.10 / 0.03 |
| Stage2 Heuristic Combat | **7.1%** (10/140) | 12.29 | 43.6% | 16.4% | 61.4 | 0.80 | 1.89 / 1.21 |
| Stage2 PPO sparse (ONNX) | **19.3%** (27/140) | 13.82 | 56.4% | 34.2% | 58.5 | 0.62 | 2.66 / 0.83 |
| Stage2 PPO sparse + Potion Conservation | **25.7%** (36/140) | 14.42 | 65.7% | 39.1% | 60.0 | 1.02 | 1.62 / 2.01 |
| Stage2 PPO hp_penalty (s2) | **25.7%** (36/140) | 14.18 | 62.1% | 41.4% | 62.4 | 0.67 | 2.89 / 0.95 |
| Stage2 PPO hp_penalty (s2) + Potion Conservation | **35.7%** (50/140) | 14.73 | 70.7% | 50.5% | 62.3 | 1.08 | 1.53 / 2.16 |

- **Best vs Stage2 Heuristic**: `+28.6%` (95% CI `[+20.7%, +35.7%]`)
- **Best vs Naive Stage2 Sparse**: `+16.4%` (95% CI `[+8.6%, +24.3%]`)
- **Sample Clear Trace**: `S4TST4` (Boss `VANTOM_BOSS`, cleared at `23/80` HP, `2` elites, `5` relics, `22` cards)
