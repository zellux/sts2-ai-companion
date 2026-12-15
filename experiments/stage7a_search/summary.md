# Stage 6 Fair Information-Set Search Report (`Combat::determinize`)

Every search branch samples hidden draw-pile order and future monster RNG strictly via `sts2-core`'s `Combat::determinize()` (zero hidden information leakage). Pure policy and policy+search results & latencies are reported separately.

## Benchmark A · 210 Standalone Hard Boss Fights (150 Seen + 60 Unseen `VANTOM_BOSS`)

| Policy | Overall Boss Win | Seen Bosses (150) | Unseen `VANTOM_BOSS` (60) | Win HP Loss | Search Trig | All P50 / P95 (ms) | Search-Only P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Policy (Stage 4 ONNX · 0 search) | **74.3%** (156/210) | 76.7% | 68.3% | 35.2 | 0.0% | 0.33 / 0.57 | 0.0 |
| Infoset Search Fast (B=3, K=4, D=12, <=25ms) | **83.3%** (175/210) | 86.0% | 76.7% | 30.3 | 59.0% | 24.41 / 32.47 | 33.4 |
| Infoset Search Deep (B=4, K=8, D=20, <=60ms) | **85.7%** (180/210) | 89.3% | 76.7% | 31.4 | 61.2% | 64.27 / 80.15 | 82.2 |

## Benchmark B · 140 Blind Act 1 Full Runs (with Stage 5 Champion Macro ONNX)

| Policy | Act 1 Clear | Boss Conv | Avg Final HP (Clear) | Search Trig | Search-Only P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure Policy + Stage 5 Macro ONNX | **77.1%** (108/140) | 82.4% | 38.2 | 0.0% | 0.0 |
| Infoset Search (Elite+Boss, B=3, K=6, D=16, <=40ms) + Macro ONNX | **86.4%** (121/140) | 91.0% | 38.6 | 24.5% | 51.3 |
