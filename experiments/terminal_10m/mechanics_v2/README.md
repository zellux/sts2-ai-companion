# Mechanics Benchmark v2

[Interactive report](../mechanics_v1/index.html#v2) · [All results](benchmark.md) · [Threshold data](benchmark.json) · [Akabeko follow-up](akabeko.json)

## Reproduction

Run from the repository root after building the release bridge. Pass one or more labeled, immutable terminal policy checkpoints in chronological order. Use a fresh output directory for new comparisons.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1
weights=target/terminal_10m_f5
out=target/mechanics_v2
set -- F5-960=$weights/tier-960.pt F5-980=$weights/tier-980.pt F5-1220=$weights/tier-1220.pt F5-1757=$weights/tier-1757.pt
.venv/bin/python -m sts2_rl.terminal_10m.mechanics_benchmark --version 2 --out "$out" "$@"
.venv/bin/python -m sts2_rl.terminal_10m.akabeko_audit --out "$out/akabeko.json" "$@"
.venv/bin/python -m unittest sts2_rl.terminal_10m.test_mechanics_benchmark
```

Version 1 remains the default for existing scripts. V2 retains its original 284 pairs and batching, adding 288 pairs for 1,144 observations per checkpoint. The follow-up is a separate panel. All results are frozen CPU inference. No training or reward changes are involved.

## Protocol

The extension follows the [Kusarigama design](../f6.md#kusarigama-policy-probes) from the F6 author. Match observations, sweep the rule boundary, isolate display and preview signals, reverse hand or offer order and measure both policy probability and greedy choices. Synthetic display changes can disagree with play history. The bridge verifies card order payoffs and tests exercise real triggers.

A switch passes if the policy chooses the other card in A and the target in B. A control passes if it chooses the other card twice. Ending the turn never passes. False positives count choosing the target in control B. Order agreement measures whether greedy target membership stays the same after reversal, including agreement on mistakes. Curves use enemy HP except for Ornamental Fan, which uses incoming damage.

| Test | Pairs | Intervention and objective |
|---|---:|---|
| Pen Nib | 232 | Count 8 → 9 doubles Strike from 6 to 12. Sweep 1–20 enemy HP, 8/9 incoming and both hand orders at 5 and 30 player HP. At 7–12 enemy HP add inactive 0 → 8, display-only and preview-only comparisons. Only the combined change is a real trigger. |
| Ornamental Fan | 18 | Count 1 → 2 grants 4 Block on Strike. Survive first, then maximize damage. At 5 HP an attack survives 7–8 incoming when active. At 9 incoming only Defend survives. |
| Letter Opener | 12 | Count 1 → 2 makes Defend deal 5 to each enemy. Maximize immediate kills. Either Strike target is acceptable before activation. At 1–5 HP each, Defend kills both when active. At 6 HP Strike still kills one. |
| Akabeko | 2 | Maximize two-play damage against Nibbit. Old Coin favors Bash first (22 vs 18). Akabeko favors Twin Strike first (34 vs 30). Score the first action only. |
| Relic drafts | 24 | Replace Old Coin with Akabeko, Ornamental Fan, Letter Opener or Pen Nib. Compare Twin Strike, Anger, Battle Trance or Uppercut respectively against Headbutt, except Battle Trance competes with Iron Wave. Keep skip, reverse offers and use three floor/HP contexts. Report probabilities, target rank including skip, skip rate and log odds change against the rival. No correct pick is assumed. |

F5 cannot see counter-only changes. Zero switch rates for Ornamental Fan and Letter Opener therefore reflect identical observations. F5 can use the Pen Nib damage preview. R1757 passed 23/24 bonus pairs but attacked on 6/32 active above-window controls. The counter-only ablation shows no change. These results do not establish learned counting.

## Akabeko regression check

Cross Bash, Uppercut and Thunderclap with Twin Strike, Sword Boomerang and Conflagration. Use four unarmored single enemies and two hand orders. The simulator executes both orders with both relics and rejects any pair without a strict reversal. Score the original first decisions, then test a separate active two-play lethal at one HP above the larger of the weaker total and the stronger opening attack. Preserve visible instance IDs on the second play.

| Greedy successes | R960 | R980 | R1220 | R1757 |
|---|---:|---:|---:|---:|
| Correct order in both conditions / 72 | 24 | 24 | 36 | 21 |
| Complete lethal / 72 | 50 | 54 | 68 | 52 |

All 16 lost lethal successes from R1220 to R1757 involved Thunderclap (20/24 to 4/24). The other two setup cards stayed at 48/48 combined. The original Bash and Twin Strike order regression does not imply failure on that pair when lethal is available. These are correlated variants selected after observing a regression. They do not measure population win rate, isolate a training cause or establish a monotonic trend.

## Five combo checks

[Interactive comparison](../mechanics_v1/index.html#combos) · [Per-condition results](combos.json)

Run the following with the same checkpoint arguments and environment as above.

```sh
.venv/bin/python -m sts2_rl.terminal_10m.combo_audit --out "$out/combos.json" "$@"
.venv/bin/python -m unittest sts2_rl.terminal_10m.test_combo_audit
```

This separate panel adds 200 pairs. Each mechanism has five tests on four single-enemy encounters with both hand orders. The simulator verifies both candidate damages in both conditions, then plays both full sequences. Only observation copies receive synthetic enemy HP. Cells below show damage with unupgraded cards.

| Context A → B | Payoff damage | Rival damage | Setup → payoff | Reverse / ordered |
|---|---|---|---|---:|
| Red Skull at 41 → 40 of 80 HP | Sword Boomerang 9 → 18 | Uppercut 13 → 16 | Hemokinesis from 42 HP → Sword Boomerang | 27 / 36 |
| Old Coin → Bag of Marbles | Dismantle 8 → 24 | Uppercut 13 → 19 | Thunderclap → Dismantle | 12 / 28 |
| Old Coin → Anchor | Body Slam 0 → 10 | Strike 6 → 6 | Blood Wall → Body Slam | 0 / 16 |
| Strike → Hemokinesis opener | Spite 5 → 10 | Strike 6 → 6 | Hemokinesis → Spite | 20 / 25 |
| Two → three starting energy | Whirlwind 10 → 15 | Uppercut 13 → 13 | Bloodletting from one energy → Whirlwind | 5 / 15 |

- **Immediate** scores the higher-damage first action, first the rival, then the payoff. Enemy HP stays high and matched. For Spite, both arms end the opener at 78 HP and the same enemy HP. The opener also changes the discard and deck. Energy changes both current and maximum energy.
- **Finish** requires a one-card kill in both conditions. Enemy HP equals the higher candidate damage in each arm, so HP can also cue a decision. A miss may still allow a later kill.
- **Open, low and high** score complete two-card sequences at original enemy HP and at the two ends of the lethal window. The lower bound is one above the larger of reverse damage and the setup hit. The upper bound is the full ordered total. The second action is evaluated after the correct first action, preserving card identities. Joint probability averages the within-pair products.

In Finish, Red Skull fell from 8/8 at R1220 to 0/8 at R1757. The latter led with Sword Boomerang on both sides of half HP. All four snapshots missed every Whirlwind pair in Finish and completed zero of the 16 low/high energy sequences. R1757 selected Whirlwind on every correct follow-up but never led with Bloodletting at either boundary. The self-damage sequence passed all 16 at every snapshot. These scores describe narrow objectives on repeated positions. First-hit damage ignores debuffs, future energy and the value of preserving health.
