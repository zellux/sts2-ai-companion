# Stage 5 Progressive Macro RL Benchmark (test, N=140 blind Act 1 seeds, Ironclad A0)

All arms share the exact same frozen Stage 4 Champion ONNX combat policy (`hp_penalty s2` + Potion Conservation) and identical seeds.

| Macro Policy | Act 1 Clear | Δ vs Heuristic (95% CI) | Avg Floor | Boss Reach | Boss Conv | Avg Deck | Elites | Card Skip | Rest Heal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 4 Baseline (Heuristic Macro) | **35.7%** (50/140) | Baseline | 14.73 | 70.7% | 50.5% | 18.0 | 0.93 | 2.5% | 69.3% |
| Tier 1 · Rewards/Skip RL (BC+PPO) | **36.4%** (51/140) | `+0.7%` [-5.7%, +7.1%] | 14.65 | 69.3% | 52.6% | 17.9 | 0.96 | 5.2% | 69.4% |
| Tier 2 · Rewards+Map+Rest RL (BC+PPO) | **41.4%** (58/140) | `+5.7%` [-2.9%, +14.3%] | 15.41 | 77.1% | 53.7% | 17.5 | 0.83 | 7.4% | 78.3% |
| Tier 3 · Full Macro RL (BC+PPO s0) | **63.6%** (89/140) | `+27.9%` [+16.4%, +39.3%] | 16.32 | 87.1% | 73.0% | 19.4 | 0.61 | 3.6% | 75.5% |
| Tier 3 · Full Macro RL (BC+PPO s1) | **68.6%** (96/140) | `+32.9%` [+22.9%, +42.9%] | 16.16 | 87.9% | 78.0% | 17.2 | 0.62 | 9.2% | 4.9% |
| Tier 3 · Full Macro RL (Scratch PPO) | **77.1%** (108/140) | `+41.4%` [+31.4%, +51.4%] | 16.69 | 93.6% | 82.4% | 19.6 | 0.59 | 0.0% | 100.0% |
