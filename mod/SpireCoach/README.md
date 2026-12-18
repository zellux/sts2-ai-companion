# Spire Coach on Apple Silicon

The v0.111.1 adapter runs in the Steam game under .NET 9. The companion runs separately using the repository Python environment, Tk and CPU ONNX Runtime. This is an independent adapter from the earlier .NET 11 loopback demo.

1. With the game closed and .NET 9 SDK available, run `mod/SpireCoach/install-mac.sh`. For a nonstandard Steam library, set `STS2_APP` to the full path of SlayTheSpire2.app. The installer copies only the plugin and its manifest.
2. Launch through Steam. Review the game's mod notice and enable Spire Coach. Restart if prompted. Check the active profile because the game can switch to separate modded saves.
3. Open `desktop/SpireCoach.command` in Finder with the repo virtual environment installed. Leave the game windowed and move or resize the coach as needed. Use the toolbar to switch between English and Chinese or toggle Always on top. The language choice persists locally.
4. Start a single-player Ironclad A0 run in Act 1. Compare the displayed round, energy, hand position (from one), target name and HP. Play a card and verify the previous advice disappears or updates. End turn and check that advice clears. Closing the game should clear advice within about half a second.
5. The coach opens in advice mode. Click **Auto-play this combat** during a playable turn to let the model play cards and end turns in this fight. It can spend resources and lose the combat. Use **Stop auto-play** to stop sending commands. A move already submitted to the game can still resolve. Battle changes, disconnects and unsupported states disarm the coach. Wait for a stable hand after the enemy turn. If a card requires a choice, resolve it manually. No rewards or map choices are automated.
6. To uninstall, quit STS2 and move only `Contents/MacOS/mods/SpireCoach` out of the game bundle. A Steam update may require a rebuild and a fresh compatibility check.

The exporter samples at most once every 80 ms. The mod sends full snapshots over UDP to 127.0.0.1 port 47222, with sorted piles and no seed. The coach can reply with the index of one move in a specific snapshot. The game regenerates legal moves and checks a single-use decision token and a 300 ms freshness limit before invoking its normal play or end-turn method. This is a trusted local protocol. The decision token prevents stale replies but does not authenticate the local app. Another process that binds the coach port while the coach is absent could receive snapshots and issue actions. Disable the mod for strictly unassisted play.

The coach drops late packets and checks the live version separately before mapping fields to the fixed Stage 2 training schema.

Only normal card plays and ending the turn are ranked. Potions, modal choices, and out-of-combat decisions are excluded. Card features use dynamic variables where available. Conditional effects, unknown content and target-specific previews can differ from the simulator. Percentages represent preference among supplied actions. Check the game before acting.

For diagnostics, look for `[SpireCoach]` in `~/Library/Application Support/SlayTheSpire2/logs/godot.log`. Run `.venv/bin/python python/test_live_coach.py` from the repository for offline checks.


## Live check

On the Apple Silicon Steam build v0.111.1 the coach resumed an Ironclad A0 Nibbits fight from its room checkpoint. The game accepted Bash, Strike, end turn, then three Strikes and recorded a win. The coach returned to idle without choosing a reward. The game rejected a redundant end request during the transition. A subsequent desktop guard against repeat end requests and empty new hands was tested offline.
