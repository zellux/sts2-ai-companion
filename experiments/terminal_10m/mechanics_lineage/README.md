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

## Ironclad tactics

[Review individual decisions](../mechanics_v1/index.html#tactical) · [Frozen results](tactical.json) · [Fixtures](../../../python/sts2_rl/terminal_10m/tactical.jsonl)

Tactical v2 covers all 33 supplied STS2 Ironclad Bench cases. C23–24 add a Flame Barrier contrast. The other 31 fixtures match v1 and all previously scored traces are unchanged. C08 has no surviving line and serves as an unscored check on the solver. C28–33 replay the unique C05 prefix through the actual decision states, including the Headbutt choice and F6 instance history. They isolate remaining depth and do not increase the main denominator. The panel is independent of the 572 pairs above.

| Checkpoint | Viable first play / 26 | Complete / 26 | Both sides / 8 |
| --- | ---: | ---: | ---: |
| F5 R100 | 12 | 9 | 0 |
| F5 R900 | 12 | 7 | 0 |
| F5 R1800 | 11 | 7 | 0 |
| F6 R87 | 13 | 7 | 0 |

In C23 and C24 the player has 1 HP and 3 energy. Both enemies have 6 HP and threaten 18 damage each. Strike must kill the single hitter. Flame Barrier blocks two hits of 6 and returns 4 damage on each hit, killing the other attacker before hit three. Both play orders work. All four checkpoints targeted A first in both cases, passing C23 only. Both encoders preserve damage per hit and hit count. These two observations alone cannot distinguish position bias from other reasons for the decision.

All four chose Thunderclap then Strike on A for C21 and C22. Swapping the attacks changes which enemy must die. The single success on C21 therefore does not establish target selection by incoming damage. Only F5 R100 completed the unique C17 retrieval line. A fixed hand order and a single greedy rollout per fixture cannot establish a broad regression.

The opt-in bridge deals the requested cards against one or two Nibbits. Bag of Preparation expands the opening hand when needed. A setup play creates the required discard slot, hand size or HP-loss history. The runner removes setup-only cards, relics and play counts from observations. It overlays fixed attack intents and 100 max HP per target. The bridge enumerates player actions and mandatory choices using the local engine. Every legal end-turn point is scored hit by hit against surviving enemies' scripted attacks, without running their native AI. For tactics, require lethal whenever possible, otherwise survival. C11–12 maximize effective damage. C23–24 require survival and a clear by the end of the enemy phase. Retaliation does not count toward direct damage or immediate lethal. The recorded traces were independently rescored with the supplied scorer, including the first missed step. The runner checks the goal, damage ceiling and full set of accepted lines against the supplied answers before scoring.

The policy receives ordinary encoded observations and all legal actions, with no task text, reference moves, future draws or solution masks. Greedy traces stop at the first irreversible mistake. A target and any mandatory pick count as part of one play. Ending early misses the next required play. Either side of a pair may have several valid solutions. Both sides must complete to pass. No auxiliary lethal prediction is inferred from the policy.

Use the checkpoint arguments from Reproduce. The optional feature only enables offline tree construction. Restore the ordinary binary afterwards.

```sh
cargo build --release --locked --features tactical
STS_TACTICAL=1 .venv/bin/python -m unittest sts2_rl.terminal_10m.test_tactical
.venv/bin/python -m sts2_rl.terminal_10m.tactical --out "$out/tactical.json" "$@"
cargo build --release --locked
```

The recorded run built trees locally and transferred the compressed observation trees to the CPU evaluator on the checkpoint host. The checkpoint digests match benchmark.json. The report embeds the same JSON in the tacticalData script for offline viewing.
