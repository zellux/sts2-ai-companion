# Iteration 2 · Fair Determinized Information-Set Search Report (Multi-Act & 3-Act Runs)

Every search branch samples hidden draw-pile order and future monster RNG strictly via `sts2-core`'s `Combat::determinize()` (zero hidden-information leakage). Pure policy and policy+search metrics and latencies are reported separately.

## 1. Standalone 300 Blind Multi-Act Combats (`contracts/stage7a_combat_seeds.json`, 100 A1 + 100 A2 Hive + 100 A3 Glory)

| Policy (Backed by Iteration 1 Multi-Act ONNX) | Overall (300) | Act 1 Overgrowth | Act 2 Hive | Act 3 Glory | Win HP Loss | Search Trig | Override Rate | All P50 / P95 (ms) | Search P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Policy (It-01 ONNX, 0 search) | **74.7%** (224/300) | 89.0% | **75.0%** | **60.0%** | 22.4 | 0.0% | 0.0% | 0.34 / 0.6 | 0.0 |
| It-02 Fast Search (B=3, K=4, D=14, <=25ms) | **78.7%** (236/300) | 94.0% | **78.0%** | **64.0%** | 18.5 | 63.5% | 21.0% | 26.85 / 32.8 | 33.7 |
| It-02 Deep Search (B=4, K=6, D=24, <=55ms) | **81.3%** (244/300) | 94.0% | **80.0%** | **70.0%** | 19.2 | 65.8% | 23.7% | 58.35 / 71.1 | 73.7 |

## 2. Locked 100 Blind 3-Act Full Runs (`contracts/stage6_3act_seeds.json`)

| Policy (Same Macro · Pure vs Fair Infoset Search) | Act 1 Clear | Act 2 Clear | **3-Act Victory** | Avg Floor | Deaths (A1/A2/A3) | Search Trig | Search P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure It-01 Combat + Stage 6 Macro (0 search) | **71%** | **5%** | **0%** (0/100) | 24.83 | 29 / 66 / 5 | 0.0% | 0.0 |
| Pure It-01 Combat + Stage 5 Macro (0 search) | **67%** | **8%** | **0%** (0/100) | 24.64 | 33 / 59 / 8 | 0.0% | 0.0 |
| It-02 Search (Elite+Boss) + Stage 6 Macro | **75%** | **10%** | **1%** (1/100) | 25.59 | 25 / 65 / 9 | 20.2% | 51.8 |
| It-02 Search (Act-Adaptive) + Stage 6 Macro | **75%** | **15%** | **0%** (0/100) | 28.11 | 25 / 60 / 15 | 43.1% | 52.7 |
| It-02 Search (Act-Adaptive) + Stage 5 Macro | **73%** | **15%** | **1%** (1/100) | 26.91 | 27 / 58 / 14 | 40.2% | 52.5 |
