# Spire Coach on Apple Silicon

The v0.111.1 adapter runs in the Steam game under .NET 9. The companion runs separately using the repository Python environment, Tk and CPU PyTorch. This is an independent adapter from the earlier .NET 11 loopback demo.

The coach needs the end-to-end terminal 10M F5 checkpoint. It loads the highest numbered `tier-*.pt` in `terminal-data/` or `target/terminal_10m_f5/` in that order. To pin a local file, set `SPIRE_COACH_F5` to its full path before launching. The client verifies the F5 arm and five-head network shape. Missing or incompatible weights stop startup. Keep checkpoints outside Git.

1. Build the local preview helper with `cargo build --release --locked` from the repository root. Keep `target/release/combat-bridge` alongside the checkout. Rebuild it when updating the plugin. With the game closed and .NET 9 SDK available, run `mod/SpireCoach/install-mac.sh`. For a nonstandard Steam library, set `STS2_APP` to the full path of SlayTheSpire2.app. The installer copies only the plugin and its manifest.
2. Launch through Steam. Review the game's mod notice and enable Spire Coach. Restart if prompted. Check the active profile because the game can switch to separate modded saves.
3. Open `desktop/SpireCoach.command` in Finder with the repo virtual environment installed. Leave the game windowed and move or resize the coach as needed. Use the toolbar to switch between English and Chinese or toggle Always on top. The language choice persists locally.
4. Choose a mode below when the corresponding button becomes available.
5. To uninstall, quit STS2 and move only `Contents/MacOS/mods/SpireCoach` out of the game bundle. A Steam update may require a rebuild and a fresh compatibility check.

## Reading the panel

Try a fixed combat example with `.venv/bin/python python/live_coach.py --demo`. It uses no checkpoint, opens no game socket and disables both auto-play buttons. Close the example and use the normal launcher for live advice.

- **Mini** keeps the next move, target and controls visible in a smaller window. **Full** restores the previous height. Use the mouse wheel or arrow keys to scroll a short window. **Pin** toggles always on top.
- **Incoming** sums displayed attack damage across enemies, including repeated hits. **Gap** subtracts current block from that sum, with a minimum of zero. It does not predict actual HP loss after powers, triggers or your next play.
- **Search override** marks a change from the original policy choice. Percentages and bars show original policy preferences. The order reflects search. The time in milliseconds covers the local decision calculation.
- **Projected line** shows the best scoring visible continuation found for the recommended play when it includes another card. Card positions refer to the current hand before any plays. Target numbers match the enemy list. **Projected clear** means the approximation removed all visible enemies. Recheck the advice after each move, especially when effects can change targets, damage or draws.
- Press **Esc** with the coach window focused to stop active auto-play. This shortcut does not intercept keys in the game.

## Controls

| Mode | Starts from | Stops at |
| --- | --- | --- |
| Advice (default) | Open the coach | No actions are sent |
| Auto-play this combat | A playable combat turn | End of this battle |
| Auto-play this run | The main menu, a normal room decision or a playable combat turn | Run end, a different session or an unsupported screen |

From the main menu, full-run mode uses Continue when the game offers it. Otherwise it selects single player, standard mode, Ironclad and A0. It never clicks Abandon. A resumed run outside the supported scope is not played. Complete first-time unlocks and timeline prompts manually. The coach never launches a second run after a win or loss.

The two automatic modes are mutually exclusive. Both can use potions. Full-run mode can spend in-game gold, select event options, add or remove cards, take rewards and lose a run. Click the active stop button before taking over. A command already received by the game may still resolve. After a manual pause, click the desired mode again at a stable decision. Use `--auto-current` or `--auto-run` with `python/live_coach.py` for an explicitly armed launch when already on a decision screen.

## How decisions work

The game adapter samples at most once every 80 ms. It waits for the action synchronizer's PlayPhase before offering combat actions. A player-side turn can still be drawing its opening hand. A fixed wait alone cannot distinguish that from a legal empty hand. The desktop waits for two matching observations before displaying advice. Changes invalidate prior recommendations. A gap of 500 ms clears all actions. A short load may resume the same run automatically, but a 12-second interruption disarms the coach.

### AI decisions

[coach_f5.py](../../python/coach_f5.py) translates the visible deck, HP, gold, inventory, route, hand, enemy intents and legal choices to the training schema. The same F5 Transformer supplies the policy and final value head throughout the run. Menus, entering the shop once, confirmation and forced moves use UI logic. The client masks explicitly lethal card costs and prevents skipping the whole reward screen while collectible items remain. It preserves the original command indices.

[coach_decision.py](../../python/coach_decision.py) computes one recommendation for both the window and automatic control. The percentages show original policy preferences. Search can rank a lower-probability action first. The window reports either the number of projected states and depth or the number of pair comparisons.

- The search considers up to eight initial choices. It batches visible successor states through F5 and expands up to two continuations per child, with at most 24 states per level and three levels. It stops expanding after a soft 140 ms budget. Each level can finish after the budget.
- The score combines the policy probability raised to 0.15 and the best observed change in value multiplied by six and clipped to ±0.35. A projected enemy wipe receives a larger bonus. These constants are engineering choices. They have no win-rate interpretation.
- Combat projections update energy, cards, health, block, targets and some powers. Branches stop at a known draw boundary. Map branches compare visible connections. Some reward, deck and shop actions update inventory or gold in a copy. Hidden rooms, random outcomes, triggered effects, conditional damage and potion effects are incompletely modeled. Where no successor can be projected, the layer compares the leading action with alternatives on restricted candidate lists. With just two opaque choices this adds no information.
- Only the first move is sent. The next move uses a fresh game observation. The search never executes speculative branches in the game or reads the seed, future draw order or private saves. Unrecognized dialogs and special event minigames may need manual intervention.

### Shared model inputs

The plugin exports game display variables for each card and legal play. It queries a cloned variable set in Normal mode for a hand card and MultiCreatureTargeting mode for each play. The client batches these values into the local bridge's stateless `live_previews` operation. Both simulator and game use [the same Rust function](../../src/preview.rs) for variable selection and hit rules, followed by RunEncoder and collate. Only the underlying game and simulator compute their respective display values. The local bridge receives no command token or game save. The F6 encoder rejects plays without a preview.

The desktop window still uses F5. For the greedy F6 client and the bounded command budget, see the [live audit](../../experiments/terminal_10m/f6-live-audit.md). Run one client at a time. Restarting the client mid-fight loses the mapping of previously seen card instances.

### Transport

The adapter sends JSON over UDP on 127.0.0.1 port 47222. Packets above 8,000 bytes use gzip. Snapshots omit seed and draw order. An action names a current candidate by index. The game regenerates legal moves and checks a single-use token and a 300 ms freshness limit. This local protocol does not authenticate the application. Another local process binding the port while the coach is absent could receive snapshots and issue commands. Disable the mod for strictly unassisted play.

## Verification

Inspect `[SpireCoach]` entries in `~/Library/Application Support/SlayTheSpire2/logs/godot.log` and compare with the game's own action and reward records. Run `.venv/bin/python -m unittest discover -s python -p 'test_*coach*.py'` for offline checks. The F5 parity test requires a local checkpoint and the release combat bridge. It compares policy and value output for bridge states against the live adapter. Search tests also check that a projected two-card kill can override an end-turn preference.

For a paired simulator smoke test, build the bridge with `cargo build --release --locked` and run `.venv/bin/python python/check_coach_search.py --seeds 12`. Each JSON line describes one run. The same seed is played once by greedy F5 and once with search. The simulator supplies its own legal actions and observations, bypassing the Mac UI. These results cannot establish the live game's win rate.

### Local smoke test

With F5 update 1757, the paired test above produced 6 victories with search and 5 with greedy play on seeds F5COACH0 through F5COACH11. Search changed the original top choice 119 times across 4,105 non-forced decisions and evaluated 37,424 projected states. The median of per-run p95 decision times was about 32 ms on the test Mac. This small development sample checks integration and latency. It does not establish a reliable improvement in win rate.

### Mac live verification, Steam v0.111.1

The F5 update 1757 session started at the main menu as Ironclad A0, defeated Vantom and The Insatiable, and ended in defeat against the Queen. The client reported `finished` and issued no further actions. The client log across restarts recorded 213 card commands, three potion uses, 47 map choices, eight rest site choices and five purchases. The session also exercised gold, card rewards, chests, events, deck previews, upgrades and a potion card prompt.

This was an integration run across builds. It included two game restarts with Continue to verify fixes for multi-card highlights and a foreground confirmation overlay. The coach also restarted for client updates, including a fix for a skipped card reward that stayed on the reward screen. The same room then yielded the remaining 16 gold and the client moved on. These counts include retries and do not measure uninterrupted performance. The final build has yet to complete a fresh three-act run without a restart or exercise the victory screen.

### Windows portability

All five C# source files share the game's managed mod entry point, Godot controls and loopback transport. The project defaults to .NET 9 AnyCPU. A win-x64 cross-build on the Mac compiled with CS8012 because the available game reference targets ARM64. Build against the matching Windows game assemblies for validation. Check the location of `release_info.json` relative to the loaded assembly, mod discovery, the F5 checkpoint path, Tk fonts and loopback reconnect on Windows. The Mac installer and Finder launcher are platform-specific. The earlier Windows read-only client does not contain this decision layer.

### Opt-in consecutive runs

Only the audit CLI with `--wins` plays multiple games. Finish the first run from its current decision or the main menu. The client requires the foreground game-over screen and a ready end-screen button. It records the game's win flag once per result screen and uses the game's post-run return to the main menu between games. It starts another standard single-player Ironclad A0 game only from a fresh solo menu. Normal desktop controls still stop at run end.

```sh
.venv/bin/python python/audit_live_coach.py target/live-audit/tier-118.pt target/live-audit/series.jsonl --wins 10
```

Use a fresh JSONL path per experiment. The sibling `series.progress.json` stores the checkpoint digest, goal, completed outcomes and latest decision. For an intentional restart use the same path and weights. A client restart during combat loses earlier card instance history. A manual screen pauses play. The client resumes from a supported screen in the same session. Create `series.progress.stop` beside the log to stop the client. A command already received may finish. The tenth victory stops the client before it leaves the result screen. Keep logs under target and inspect game acceptance separately from sent commands.
