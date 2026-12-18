# F5 combat history training log

## 2026-12-18 · R1757 warm start

The baseline can learn to correct a systematic preview error when card identity, upgrade and combat context distinguish the outcomes. The experiment tests whether recent decisions improve that context and whether suppressing previews helps. All three variants below share the same new architecture. The production F5 adapter and its checkpoint stay unchanged.

### Inputs and targets

The shared Transformer receives up to 32 previous decisions from this fight, ordered by relative age, plus a summary token. Each event records action type, card or potion identity, upgrade, target rank, round boundary, observed player HP change, HP loss hits and the five effects below. The summary carries the simulator's HP loss flag this turn, HP loss hits this fight, plays this turn and draws this fight. The window belongs to one trajectory and resets between fights. The new projection, token type and effect head start fresh. The original action token type and all five value heads transfer from F5.

- `--history` keeps the original previews. Adding `--raw-cards` masks combat card block flags, effect previews, repeats, derived damage, lethal and useful block. Card ID, upgrade, current cost, type, targeting, powers and legal actions remain available. Macro features stay unchanged.
- The policy scores legal actions. The five value heads estimate discounted returns for clearing the first boss, reaching and clearing the second boss, reaching the third boss and winning. At γ = 0.996, success 100 discount steps away contributes about 0.67. The live F5 adapter exposes only the final value alongside the action distribution.
- `--aux-coef` defaults to zero. During joint PPO, the optional linear head reads the chosen action token before execution. Its labels come from the subsequent snapshot. Smooth L1 covers summed enemy HP decreases divided by 20, net player block change divided by 20, energy change divided by 3 and draws divided by 5. Binary cross-entropy covers any observed enemy HP crossing zero. Average the five losses across valid decisions and add the weighted mean to PPO. Rewards, milestone targets and critic-only warmup stay unchanged.
- Skip supervision across turns, pending choices, missing enemies and combat exits. A final blow that jumps to rewards supplies no damage or kill label. These deltas include triggered effects and cannot recover overkill or individual hits. Only later observations can see the event.

### CPU smoke checks

Two Ironclad A0 training seeds per variant, HISTDEC12256 and HISTDEC12257. Each variant completed one joint update with 26 optimizer steps. The two masked variants produced identical rollout summaries before the first update. Their losses differ as the optimizer changes the network. Reloading the auxiliary checkpoint at the same round succeeded.

| History variant | Decisions | Value loss | Policy KL | Auxiliary samples | Auxiliary loss |
|---|---:|---:|---:|---:|---:|
| Previews | 811 | 0.56889 | 0.00818 | off | — |
| Masked | 824 | 0.56957 | 0.01272 | off | — |
| Masked + weight 0.1 | 824 | 0.56968 | 0.01176 | 337 | 0.26209 |

With seed 1, two consecutive Strikes each previewed 6. Inklet lost 1 then 6 HP as its single Slippery stack expired. Vantom lost 1 then 1 with stacks remaining. The test checks labels. Predictive accuracy and win rates remain unmeasured. For a strength comparison, train each arm and the original F5 control for equal budgets, then compare on paired held-out seeds and separately report capped hits and missed lethal opportunities.

### Reproduce

Build the current bridge with `cargo build --release --locked`. Use a distinct output directory per variant. Remove `--aux-coef 0.1` for the masked control and also remove `--raw-cards` for the preview control.

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.terminal_10m.train_curriculum \
  --multi-head --history --raw-cards --aux-coef 0.1 \
  --initial terminal-data/tier-1757.pt --size 2 --batch-size 32 \
  --critic-warmup-rounds 0 --device cpu --rollout-procs 1 --engines-per-proc 2 \
  --seed-prefix HISTDEC --out target/history-raw --rounds 1
```

This experiment uses the simulator training path. CUDA throughput, live history collection and ONNX parity remain untested.
