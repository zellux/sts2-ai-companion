# F11 v2 · High-Ascension Focus & Public Double-Boss State

Continues [F11 v1](../f11_mix/README.md) from its latest saved checkpoint (R179,
`next_seed = 1257984`, absolute exploration step `1379`) with a fresh round
counter (`experiment = "F11-v2"`, `input_version = 8`, `num_value_heads = 6`).

## Changes from F11 v1

1. **Leak-free public double-boss observation (`input_version = 8`)**:
   - `src/main.rs` exposes `boss_encounters_visited`, `has_second_boss`, and
     `on_second_boss`. `boss_id` remains the Act 3 first boss through Boss 1
     and post-Boss-1 rewards/map (zero second-boss leak), switching to the
     second boss only once the player enters Boss 2 (`on_second_boss = true`).
   - `AscensionV2Encoder` appends two zero-initialized columns after the ten
     ascension indicators on `run`: `double_boss_ahead` (`has_second_boss and
     not on_second_boss`) and `on_second_boss`.
2. **High-ascension sampling & per-bucket advantage normalization**:
   - Fixed 512-game batch quotas: **A10 = 300 (58.6%)**, **A9 = 128 (25.0%)**,
     **A8 = 36 (7.0%)**, **A0–A7 = 6 each (48 total, 9.4%)** — raising A10
     throughput ~8x from v1's 38 games/round while preserving A0–A7 anchors.
   - `update_multihead` normalizes per-head GAE advantages separately within
     four difficulty buckets (`A0–7`, `A8`, `A9`, `A10`) so A10 residuals are
     not diluted by A0–A8 variance.
3. **Six-head milestone critic (`pass_act3_boss1`) & stronger Victory weight**:
   - Inserts `pass_act3_boss1` at head index `4` while preserving `victory` at
     index `5` (`-1`). Migration warm-starts head `4` from v1's `victory`
     weights with zeroed AdamW moments and preserves all other heads' weights
     and AdamW moments identically.
   - Sets `victory_min_weight = 0.60` (up from `0.25`) and runs 2 rounds of
     Critic-only warmup (`critic_warmup_rounds = 2`, `policy_kl = 0`) without
     perturbing the adaptive LR window.

## 4090 Deployment

Run in a fresh sibling `f11_v2` copied from the frozen `f9_gamma1` runtime tree
with updated `src/main.rs` and `f11_mix`'s last 50 exploration traffic files:

```bash
d=python/sts2_rl/terminal_10m
echo "d09c38cc12db956439670ee3c763352dc8538fefe3f6507859a63a8ee0c80eaa  $d/learning.py" | sha256sum -c -
mkdir -p boost
cp ../f11_mix/boost/traffic-{1330..1379}.json boost/
cp ascension_v2.py "$d/"
patch -d "$d" -p1 < runtime.patch
export PATH="$HOME/.cargo/bin:$PATH" PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python verify.py ../f11_mix/boost/tier-179.pt
.venv/bin/python smoke.py ../f11_mix/boost/tier-179.pt
bash train.sh 400 >> run.log 2>&1
```

Fixed greedy evaluation uses the exact `F11FIX000000+` panel via
`bash experiments/terminal_10m/f11_v2/watch.sh` on the Studio.
