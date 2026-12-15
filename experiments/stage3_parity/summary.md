# Stage 3 Cross-Language Parity & Latency Report (Python ↔ C#)

- **Status**: **PASSED**
- **Platform**: `macOS 27.0.1 (Arm64)`, `.NET 11.0.1`
- **ONNX SHA-256**: `4ba65992b46482bcf16fafa3b98b9ec7d5efe5349fed7129b4aea3f9e70e8e76`
- **Snapshots**: `120` (`play=105`, `decision=15`, `near_ties=5`)

## 1. 13-Tensor Encoding Parity (C# vs Python)
- Max float32 abs diff: `2.980E-008` (`pile_counts[189]`)
- Int64 ID mismatches (cards/relics/potions/actions): `0`
- Bool mask mismatches (enemy/hand/action): `0`

## 2. ONNX Runtime Inference Parity (C# ORT vs Python ORT)
- Max valid logit abs diff: `7.153E-007`
- Max valid prob abs diff: `1.192E-007`
- Max value head abs diff: `2.980E-007`
- Top-1 match (all 120): `120/120` (`100.00%`)
- Top-3 match (all 120): `120/120` (`100.00%`)
- Non-tie Top-1 / Top-3 match (115): `115/115` / `115/115`

## 3. Warmed-Up End-to-End Latency (JSON Parse + C# Encode + ORT CPU, 360 runs)
- End-to-End P50 / P95 / P99 / Max: **`0.197 ms` / `0.226 ms` / `0.237 ms` / `0.440 ms`** (Target P95 `< 150 ms`)
- C# Encode P50 / P95: `0.004 ms` / `0.007 ms`
- C# ORT CPU P50 / P95: `0.140 ms` / `0.142 ms`

## 4. Fail-Safe Protocol Guards
- Version mismatch refused: `True`
- Candidate overflow (>64) refused without truncation: `True`
- Unknown action type refused: `True`
