# F8 v4 visible combat inputs

This experiment branches from the original F8 R180 checkpoint with the same 512-game windows as F8 R181 through R280. The local round index starts at one. Its first training sample comes from the migrated parent. The parent and legacy checkpoints stay on their original input layouts. The comparison uses historical training seeds and has no independent greedy result yet.

## Information available at each decision

- Combat features include plays this turn, whether the player lost HP this turn, the number of losses of HP and cards drawn in combat. The enemy token carries the six-card Wither countdown, Plow threshold scaled by 200 without clipping, continuation powers and Test Subject form. Bound markers apply to hand and candidate cards. Macro candidates carry the explicit base block flag, averaged for bundles.
- The last four executed decisions are local to each combat, including play, choice, end and potion events. Names use existing embeddings. Upgrade level, same-turn flag, and target rank are numeric. Pass the executed action index to RunEncoder.advance on every transition. Save and fork the public observation with its memory when branching. Stateless snapshots have no historical context.
- Up to three known cards are retained after explicit top placement, including Headbutt with a single discard or a selection prompt. Draws consume known cards. Unexpected pile changes discard uncertain knowledge. This is conservative and does not reconstruct every automatic effect or detect a shuffle invisible to all public counters. The simulator never supplies a hidden top or RNG state.
- The legacy targeted HP depletion bit stays intact. New estimates distinguish a continuation power, a permanent target kill, a potential last enemy kill and other blockers. These estimates depend on the existing targeted attack preview. They are not exact simulations of area, potion or triggered damage.
- Sorted draw, discard and exhaust rows carry card identity, upgrades, current energy cost, X cost, base replays, exhaust, retain, enchantment amount and bonus damage. Each pile pools attribute-weighted embeddings and normalizes by the square root of its card count. It does not expose instance IDs or ordering. The summary can lose distinctions between copies of one card. No attention positions are added.

## Start and resume

Use an isolated project copy with the verified simulator registry and the original parent state.json alongside tier-180.pt. Run the same command to resume. The training lock prevents concurrent writers. Keep the parent and the generated state.json and paths unchanged. The original F8 STOP belongs to its own directory. Use a STOP in the new output directory to pause at a round boundary.

```sh
export PATH="$HOME/.cargo/bin:$PATH" PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum --f8 --v4 \
  --initial ../terminal_10m_f8/tier-180.pt --first-offset 385536 \
  --out target/terminal_10m_f8_v4 --rounds 100 --keep-every 20 \
  --device cuda --bf16 --size 512 --batch-size 256 --critic-warmup-rounds 0 \
  --rollout-procs 8 --engines-per-proc 16
```

The upgrade inserts zero projection columns and zero AdamW moments, preserving old embedding offsets. It carries over both RNG states, the PPO controller window and ten rounds of milestone counts. The model has 11,334,470 parameters. Input preflight validates the v3 vocabularies and events. V4 guards also check pile agreement, cardinality, ordering and required counters. Offline evaluate selects the layout from a checkpoint. No live client or ONNX model has been promoted.

## Startup checks on 2026-12-20

Release build and Stage 1 replay passed. The terminal test suite ran 116 cases with two skips and no failures. A paired CPU FP32 replay on the R180 weights agreed on all 529 greedy decisions with maximum probability difference 1.14e-6 and value logit difference 2.87e-6 or less. The CUDA initial checkpoint preserved all parent weights and optimizer moments outside the inserted zeros. Round one reloaded with 125 AdamW states, cursor 386048 and nonzero changes in all five extended projections. The first two rounds checked 404,442 decisions with no input errors or truncations. KL early stopping consumed 32.2% and 79.5% of the respective decision budgets. These checks establish operation only. A future comparison should use fresh paired greedy seeds, check whole-game wins and report conditional boss conversion, card cycle probes and truncations separately.
