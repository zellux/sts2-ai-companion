# F6 live input audit, 2026-12-18

## Scope and setup

Steam v0.111.1 on Apple Silicon, SpireCoach a9cc9cb, Ironclad A0. The Mac and the 4090 training checkout started at 7805979. The pinned F6 update 118 checkpoint had SHA-256 `3cf2096ca62afe1b1ce34d27311f0505ce7f5782514be37f21461d576a54c241`. The client ran greedy CPU inference through LiveAdapter and RunEncoder. Menu and forced UI moves bypass the network. The desktop F5 lookahead was outside this test.

1. Back up the plugin, build and install SpireCoach with the game closed, then launch through Steam. Verify the mod initializer in godot.log. Close any other coach client.
2. Run the observer with a fresh output path. The default sends no commands. The optional command budget includes menu transitions and can advance an existing save. Start from a new standard game for this test.
3. Compare the first stable snapshot against the screen. Match command indices to the mod's acceptance log, card names and targets to game records, and damage to successive snapshots. Keep raw JSONL and weights in ignored local storage.

```sh
ck=target/live-audit/tier-118.pt
.venv/bin/python python/audit_live_coach.py "$ck" target/live-audit/observe.jsonl
.venv/bin/python python/audit_live_coach.py "$ck" target/live-audit/start.jsonl --send 20 --stop-before-combat
.venv/bin/python python/audit_live_coach.py "$ck" target/live-audit/fight.jsonl --send 17
```

## Live evidence

The first client stopped at a manual UserOverlay signal after six commands. A second observation also saw it. Once combat was visible a fresh client handled the next 17 commands. All 23 indices matched accepted=True in order. The run stopped at floor 3, Dense Vegetation, with 63/80 HP, 118 gold and Inflame added. This covered one four-turn battle, nine plays and three end turns. It did not test uninterrupted autoplay.

The floor 2 opening screen and snapshot agreed on 80/80 HP, 99 gold, three energy, five draw cards, empty discard, two relics, and Defend, Strike, Strike, Defend, Strike. Enemy HP was 13, 28 and 9. Attack intents of 3 and 4 yielded 7 incoming in combat feature 13 after rescaling. The middle StatusCard intent retained its category but omitted the displayed quantity of one. The training bridge also exposes only kind and optional attack here. The three enemy IDs encoded as 53, 103 and 104. Card instance 10 moved from the last position on turn 2 to the first on turn 3 after reshuffling. Both relics showed no counter. Active counters remain untested.

## Target preview discrepancy

| Probe | Hand Strike | Action damage in feature 23 after rescaling | Actual target HP |
| --- | ---: | ---: | --- |
| Live turn 2 after Bash, Vulnerable 2 | 6 | 6 | 20 to 11 |
| Live turn 3, Vulnerable 1 | 6 | 6 | 11 to 2 |
| 4090 release bridge, Vulnerable 2 | 6 | 9 | 20 to 11 |

On the training host the running worker executable matched the release binary by SHA-256. Both checkouts had identical src/main.rs and stage2/encoder.py hashes. A separate process used Combat.reset with seed 0, encounter 16 (SLIMES_WEAK) and deck Bash, StrikeIronclad, DefendIronclad. Play Bash on TWIG_SLIME_M at 28 HP. Inspect each Strike action before stepping the same target. The three previews were 6, 9 and 6. RunEncoder(f6=True).combat.encode produced 9 for that target after multiplying column 23 by damage_scale. This isolates the mechanic without replaying the entire live run or validating optimizer updates.

The Rust bridge queries card_preview with a target. The live Exporter sends only hand DynamicVars.IntValue and omits play.preview. The shared Stage2Encoder falls back to the hand value. The target's Vulnerable stacks were present. The command and game resolution were correct. The live preview defect remains open.

Use one shared input contract and validation path. Query each engine for target-specific values and keep hand and action previews distinct. Test two targets with and without Vulnerable in the same hand. Require action previews for live F6 before automated play once the exporter supports them. Check the F5 search projection separately because it currently applies modifiers itself.
