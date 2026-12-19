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

The Rust bridge queries card_preview with a target. The live Exporter sends only hand DynamicVars.IntValue and omits play.preview. The shared Stage2Encoder falls back to the hand value. The target's Vulnerable stacks were present. The command and game resolution were correct. This describes the initial build. The follow-up below fixes the missing action preview.

## Follow-up with shared previews

Commits 5554e91, c5f9263 and 78ef254 route both sources through src/preview.rs. The game supplies cloned display variables per hand card and play. The simulator supplies card_preview values. Both feed the same hit rules, RunEncoder and collate. F6 rejects a missing play preview. F5 lookahead skips its legacy modifier calculation when a resolved action preview is present. Search remains approximate after hypothetical changes to powers or hand size.

Run the following checks after rebuilding both components.

```sh
cargo build --release --locked
.venv/bin/python python/check.py
.venv/bin/python -m unittest discover -s python -p 'test_*coach*.py'
PYTHONPATH=python .venv/bin/python -m unittest sts2_rl.terminal_10m.test_f6 sts2_rl.terminal_10m.test_mechanics sts2_rl.terminal_10m.test_env
```

All 27 coach tests and 12 learner tests passed. The Bash regression uses encounter 16, seed 0, no relics and the three-card deck above. It compares all eight collated groups including masks and IDs against a simulated wire packet with independently specified display values. The same simulator probe on the unchanged 4090 checkout and the patched Mac produced matching SHA-256 prefixes for each group. Relic and potion groups were empty. This is a controlled input comparison. Actual game observations below come from different fights.

### Live continuation

The client used the same pinned weights. After a restart it sent 15 commands before the new guard caught a stale reference to unprocessed actions in the Python adapter. The client stopped before playing a card. After fixing the reference, three bounded sessions sent 38, 30 and 3 commands. All 86 commands matched the game log in order. The next restart restored the floor 13 rewards. Repeating the selections produced an identical visible run snapshot on the map. Another 26 commands matched the new log. The 112 accepted commands include these repeated selections.

| Floor | Comparison | Observed result |
| --- | --- | --- |
| 6 | Taunt followed by a Vulnerable target | Hand Strike 6, action Strike 9. The chosen Fiend Fire dealt 3 × 10, from 33 HP to 3. |
| 8 | Strength 2 plus Vulnerable | Strike dealt 12, from 81 to 69. Later Twin Strike dealt 20, from 23 to 3. |
| 13 | Paper Phrog, Strike Dummy and four spawned Wrigglers | Fiend Fire killed the parasite. Strike dealt 11 to an unmarked Wriggler, from 21 to 10. |
| 14 | Strike Dummy and Vulnerable with Paper Phrog | Strike dealt 15, from 34 to 19. |
| 16 | Rest with Stone Humidifier | Both game and decoded heal feature showed 27 at 65/90 HP. Healing capped at 90 and the relic raised maximum HP by 5. The resulting health was 95/95. |
| 17 | Vantom with eight Slippery stacks | Twin Strike predicted 2 HP damage. HP went from 173 to 171 and stacks from 8 to 6. The client stopped on turn one. |

For each sent attack with positive predicted HP damage and a same-turn successor retaining the enemy count and target type, compare action column 23 multiplied by damage_scale against the HP delta, capped at starting HP. All 16 comparable attacks matched. Three positive block previews also matched the same-turn block delta. These checks exclude kills that remove targets and cannot disambiguate every reordering of identical enemies.

### Additional findings

- Rest decisions on floors 7 and 9 encoded zero healing. Commit 90f64aa passes the game API's heal amount through to the shared macro encoder. Verified on floor 16.
- In the floor 11 shop, four affordable cards preceded the first potion, assigning it position 4 instead of category index 0. The updated exporter looks up the original index within the full category and keeps UI commands separate. The build and adapter test passed. A second live shop has not yet been checked.
- The Mac exports Self and the training simulator exports Myself for Defend. The protocol only lists Self_. Both map to the same unknown category. Changing this would shift the trained input distribution. Leave it for paired model evaluation.
- Brief room transitions exposed the previous screen with the new floor number. No stale command was accepted in these traces. StatusCard quantity, special selection prompts and full-run parity remain outside the verified coverage.

## First victory and upgrade audit

The Ironclad A0 game reached the floor 48 victory screen. The series credited one win and returned to the menu. Singleplayer was disabled pending an Ironclad timeline unlock. After manual interaction with the timeline, the client started game two. The unlock added cards to the available pool, so the runs do not have identical unlock conditions.

Run the following from the checkout with the private trace segments in chronological order. The scanner returns nonzero for review findings, including unknown cards and possible multi-card upgrades. It pairs only complete model decisions within each file. Forced clicks have no tensor and are excluded. Counts include revisited screens.

```sh
.venv/bin/python python/audit_coach_inputs.py target/live-audit/{start,fight,after,combat2,relics,map,camp,continue1,series}.jsonl
```

At the first result the files contained 337 decisions, 772 hand rows and 1,075 card-bearing action rows including 191 noncombat cards. Both deck upgrade fractions, the upgradable fraction and all checked hand and candidate upgrade bits agreed with the snapshots. No fully upgraded deck or simultaneous conversion of multiple existing base copies was observed. The comparison uses counts by card kind, so changes between captures or a replacement of the same kind can be ambiguous. Draw, discard and exhaust checks cover pile sizes only. Snapshot agreement alone cannot establish that every game field was exported.

- Floor 28 smithing changed only Crimson Mantle, from 3 upgraded cards in 23 to 4 in 23.
- Floor 30 offered three upgraded attacks after Molten Egg. Floor 37 Orrery yielded five already upgraded picks, moving from 9/26 to 14/31 without changing earlier cards.
- Floor 48 Wither displayed +1 and +2 using a separate fake level. The real upgrade field stayed zero and the hand damage feature tracked 3, 6 and 9 damage.

### Differences by source

- Live adapter. On floor 19 the returned Inflame had no payload and its special reward bit was zero. On floor 38 Hungry for Mushrooms appeared as an ancient. The plugin now reads the actual event class and the special reward's private card field on game v0.111.1. Recheck this field after game updates. These changes compiled locally and await a fresh game process.
- Live adapter. Ordinary event tags were absent. Regenerate the checked-in lookup with `python/coach_event_tags.py` after simulator changes. It extracts 113 literal keys and handles two dynamic patterns. Unknown keys still use the empty tag. Offline replay through game two floor 9 resolved all 30 observed ordinary option rows. The ongoing client still runs the original code.
- Shared F6 vocabulary. Two shop observations on floor 21 mapped TheBomb to card ID 1. A separate synthetic shop passed through RunEncoder on the 4090 training checkout returned IDs 1 and 31 for TheBomb and DefendIronclad respectively. The lookup loses card identity while other features remain available. Training exposure frequency and policy impact are unmeasured. Preserve the existing checkpoint vocabulary pending a versioned migration.

## F7 continuation on 2026-12-19

Two F6 wins and zero losses were recorded before switching clients at the main menu. Merge a0fc200 includes upstream 98132b0. The Mac now uses the 4090 F7 tier 003 five-head checkpoint (update 3, input version 2, SHA-256 `7791b2083c9983e87569cb719d0cc557731df5d66d41138f758082efb1f614cc`). Its independent series targets eight additional wins. Keep the two checkpoint cohorts separate when interpreting results.

1. Build the release bridge and run the compatibility check. Run the coach and terminal input suites. Build and install the release plugin with the game closed.
2. Launch the game through Steam. Run the background audit with no second UDP client. The only owner of game actions is the audit client. The first occurrence of a live input violation is saved locally under `f7.input-errors`.
3. Review the two progress files separately and cross-check the F7 trace with the scanner.

```sh
.venv/bin/python python/audit_live_coach.py target/live-audit/f7-tier-003.pt target/live-audit/f7.jsonl --wins 8
.venv/bin/python python/audit_coach_inputs.py target/live-audit/f7.jsonl
```

Offline replay through the new adapter and v2 encoder covered 599 model decisions from the two prior trace segments continue1 and series. The live vocabulary check returned no unresolved identifiers. Both shop rows for TheBomb now encoded ID 544. This checks the recorded inputs only. Missing fields in old snapshots cannot be recovered by replay.

On the Mac the series cleared two mandatory timeline unlocks, returned to single player and embarked as Ironclad A0. By act 1 floor 3 the scanner checked 18 decisions, 55 hand rows and 62 card-bearing action rows without a mismatch. For Defend, 26 hand and 20 action rows used the self target columns 22 and 35 with unknown columns 20 and 33 clear. These are interim observations.

## Three-win sanity check, 2026-12-19

The three completed runs in this test series correspond to three separate game history records. All were standard Ironclad A0 with no run modifiers, three boss rooms, 48 floors, win true and abandoned false. The last bosses were Aeonglass, Queen and Test Subject. Final HP was 76/132, 26/81 and 57/100. Earlier setup runs are excluded. The first win included restarts during plugin debugging, so these runs are unsuitable for an unbiased live win-rate estimate.

Across the archived traces, 965 sent in-run actions paired with policy probabilities and all chose a maximum among retained candidates. None of the 649 recorded combat sends showed a reduction in the exported action count at the Python filtering step. Another 360 in-run sends used deterministic interface handling without model scores, including 130 proceeds, 94 travel actions and 56 reward claims. This check cannot detect omitted actions before export. It does not certify full simulator equivalence.

For a comparison, run the same two checkpoint files on the Mac CPU with the local release simulator, using the 60 fixed Stage 6 development seeds for each model. Use RunEncoder with f6 enabled, v1 for F6 and v2 for F7, load each five-head state strictly and run policy_episodes in greedy mode with groups of ten and the 2,500-step cap. The simulator uses its own legal actions and seeds. These dev results provide context only.

F6 update 118 won 31/60 and F7 update 3 won 27/60, with no truncations in either set. Treating these rates as independent live win probabilities for illustration only gives (31/60)^2 × (27/60) ≈ 12.0% for the opening three wins. The fourth live run lost to The Obscura on floor 21. The client stopped on the result screen. Final live totals were F6 2/2 and F7 1/2.
