# F5 to F6 mechanics comparison

[Interactive report](../mechanics_v1/index.html) · [Benchmark](benchmark.md) · [Akabeko](akabeko.json) · [Five combo checks](combos.json)

The fixed panel uses F5 R100, R900 and R1800 for early, middle and late training. R1800 initialized F6. F6 R87 was the latest complete checkpoint when copied at 22:12 PST on December 18, 2026. Its round count restarted at the transition. This is a frozen comparison. F6 differs in visible inputs and training history, so the comparison cannot isolate a causal effect of the new features.

The CPU evaluation used the training worktree at `7805979` with the three offline runners from `3d01b77`. Each checkpoint SHA-256 matches across all panels. F6 uses its own encoder with visible relic counters. The F5 encoder cannot distinguish a counter-only edit. No labels or simulator futures were provided to the policy.

The [v2 protocol](../mechanics_v2/README.md) includes all 284 v1 pairs, so the 572-pair total counts them once. The separate v1 run matched the corresponding v2 rows exactly. The 72 Akabeko order pairs, 72 Akabeko lethal sequences and 200 combo checks are separate diagnostics. The original [late F5 comparison](../mechanics_v2/benchmark.md) and [32-node historical panel](../skill_history.json) remain available.

## Reproduce

Use stable copies of all checkpoints. In particular, training can rotate non-milestone files. The exact digests are in benchmark.json.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=target/mechanics_lineage
f5=target/terminal_10m_f5
set -- F5-100=$f5/tier-100.pt F5-900=$f5/tier-900.pt F5-1800=$f5/tier-1800.pt F6-87=target/mechanics_lineage/f6/tier-087.pt
.venv/bin/python -m sts2_rl.terminal_10m.mechanics_benchmark --version 2 --out "$out" "$@"
.venv/bin/python -m sts2_rl.terminal_10m.akabeko_audit --out "$out/akabeko.json" "$@"
.venv/bin/python -m sts2_rl.terminal_10m.combo_audit --out "$out/combos.json" "$@"
```

## Bash and Twin Strike control

[Results](bash.json) · [Interactive comparison](../mechanics_v1/index.html#akabeko) · [Blog postscript](../../../docs/research.html#story-mechanics)

Use the same labels, paths and output directory as above.

```sh
.venv/bin/python -m sts2_rl.terminal_10m.bash_audit --out "$out/bash.json" "$@"
.venv/bin/python -m unittest sts2_rl.terminal_10m.test_bash_audit
```

Hold Burning Blood fixed. Remove Akabeko entirely in the plain arm. Replay both orders in the engine for five enemies and both hand orders. Without Akabeko, Bash first deals 8 + 7 + 7 = 22 against 18 in reverse. With Akabeko, Twin Strike first deals 13 + 13 + 8 = 34 against 16 + 7 + 7 = 30. Evaluate both steps, preserving visible card IDs. The first action must maximize this turn's damage. Conditional follow-up scores use the state after a correct opener. A completed sequence requires both greedy actions.

- **Open** compares the two loadouts at original enemy HP (10 pairs).
- **Matched** sets both sides to the same 31–34 enemy HP (40 pairs). Only the active arm can kill. This holds HP constant while changing the relic.
- **Lethal** compares 19–22 HP without Akabeko against 31–34 HP with it (40 pairs). Both must choose the better order to kill. HP differs across arms, so do not attribute all changes to the relic.

The last two comparisons reuse the same active observations. There are 140 distinct two-step probes. The original Nibbit subsets are included in totals. Joint passes are intersections on matched cases. These behaviors permit alternative explanations such as reacting to damage previews or lethal opportunities. They cannot establish an internal representation of Vulnerable or Vigor.
