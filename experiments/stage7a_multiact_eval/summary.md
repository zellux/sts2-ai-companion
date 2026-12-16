# Iteration 1 · Multi-Act Combat RL Fine-Tuning Report (Act 1 + Act 2 Hive + Act 3 Glory)

## 1. Standalone 300-Fight Multi-Act Combat Benchmark (100 Act 1 + 100 Act 2 + 100 Act 3)

| Combat Model (Same 344K `SetCandidateActorCritic`) | Overall (300) | Act 1 Overgrowth | Act 2 Hive | Act 3 Glory | Win HP Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 4 Act-1 Combat ONNX | 73.0% | 88.0% | 70.0% | 61.0% | 22.2 |
| **Iteration 1 Multi-Act Combat ONNX** | **74.7%** | **89.0%** | **75.0%** | **60.0%** | **22.4** |

- Paired ΔWin (300 fights): **`+1.7%`** (95% CI `[-0.7%, +4.3%]`)

## 2. Locked 100 Blind 3-Act Full Runs (`contracts/stage6_3act_seeds.json`)

| Policy | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Deaths (A1/A2/A3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 6 Baseline (S4 Combat + S6 Macro) | 70% | **5%** | **0%** (0/100) | 25.03 | 30 / 65 / 5 |
| It-01 Combat + Stage 6 3-Act Macro | 71% | **5%** | **0%** (0/100) | 25.35 | 29 / 66 / 5 |
| It-01 Combat + Stage 5 Act-1 Macro | 67% | **8%** | **0%** (0/100) | 25.18 | 33 / 59 / 8 |
| It-01 Combat + Heuristic Macro | 37% | **4%** | **1%** (1/100) | 19.74 | 63 / 33 / 3 |
