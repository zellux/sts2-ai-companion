# Attack preview audit and F5 R1757 sensitivity

The simulator can resolve an attack correctly while reporting misleading action features to F5. In controlled fights, Twin Strike+ won against 11 HP with its lethal bit off. Spite+ against 12 HP showed lethal and dealt only 5. [Recorded differences and paired runs](f5_attack_previews.json) include the binary and checkpoint hashes.

## Where the information is lost

The [bridge](../../src/main.rs#L315) summarizes dynamic variables from the current preview. Repeat defaults to one and only changes when the preview supplies a Repeat variable. A hit count determined during resolution can be absent or conditional. The [combat encoder](../../python/sts2_rl/stage2/encoder.py#L324) multiplies damage by repeat and subtracts block to populate action columns 22–24. The [F5 encoder](../../python/sts2_rl/terminal_10m/observation.py#L75) copies those columns. F5 can also use card identity and the rest of the state. These features are inputs, not predictions made by the network.

## Controlled transitions

[The audit](../../python/check_attack_previews.py) tested all 37 Ironclad attacks in the bridge catalog, both upgrade levels, against a single unblocked Ceremonial Beast with no relics. Seven setups covered baseline, Strength, Vulnerable, both, HP loss, player block and three exhausted cards. Each test measured immediate enemy HP loss after one play. Two runs returned identical results.

| Source of difference | Cards | Mismatches |
|---|---|---:|
| Fixed two hits, preview says one | Twin Strike, Thrash | 28 |
| Remaining hand determines hits | Fiend Fire | 14 |
| Repeat requires HP loss this turn | Spite | 12 |
| Extra hit against Vulnerable | Dismantle | 4 |
| Hits depend on damage history | Tear Asunder | 2 |
| Requires three exhausted cards | Pact's End | 12 |
| Untargeted preview omits enemy Vulnerable | Breakthrough, Conflagration, Howl from Beyond, Stomp, Sword Boomerang, Thunderclap, Whirlwind | 28 |

100 of 518 cases differed. Of these, 60 had a specific target. The other 40 had no target ID. The latter compare generic damage to the lone enemy's loss and cannot establish per-enemy damage in a multi-enemy fight. The test matrix weights every setup equally. Its mismatch fraction does not estimate frequency during play. It does not cover every relic, power, hand size, enemy defense or delayed effect.

## Paired sensitivity check

[The paired runner](../../python/check_f5_hit_counts.py) used A0 seeds F5ASC0–31, greedy R1757, no search. It changed only action previews for Twin Strike, Thrash, Fiend Fire and Dismantle on Vulnerable targets. Hand previews and game rules stayed fixed. This intervention approximates normal hit counts and does not model every triggered effect. Both arms re-score the same current state, then play either the original or adjusted pick. Later trajectories can diverge.

All 32 baseline ending floors and outcomes matched the [previous panel](f5_r1757_ascension.md). Across 7,942 non-forced baseline combat decisions, 1,036 received an edited preview and 127 changed top action (12.3% of edited states, across 24 runs). Baseline wins were 10/32 and adjusted wins were 12/32. F5ASC14 and F5ASC30 flipped from floor 48 losses to wins. No win flipped to a loss. Mean ending floor was 44.22 in both arms. Two discordant pairs give a two-sided exact McNemar p-value of 0.5. A larger independent evaluation is needed before inferring a gain.

## Reproduce

Run with the release bridge and local R1757 checkpoint. The first command emits the controlled results and the second emits the paired rows.

```sh
.venv/bin/python python/check_attack_previews.py
SPIRE_COACH_F5="$PWD/terminal-data/tier-1757.pt" .venv/bin/python python/check_f5_hit_counts.py --seeds 32
```
