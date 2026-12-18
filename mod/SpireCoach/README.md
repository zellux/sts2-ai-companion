# Spire Coach on Apple Silicon

The v0.111.1 adapter runs in the Steam game under .NET 9. The companion runs separately using the repository Python environment, Tk and CPU ONNX Runtime. This is an independent adapter from the earlier .NET 11 loopback demo.

1. With the game closed and .NET 9 SDK available, run `mod/SpireCoach/install-mac.sh`. For a nonstandard Steam library, set `STS2_APP` to the full path of SlayTheSpire2.app. The installer copies only the plugin and its manifest.
2. Launch through Steam. Review the game's mod notice and enable Spire Coach. Restart if prompted. Check the active profile because the game can switch to separate modded saves.
3. Open `desktop/SpireCoach.command` in Finder with the repo virtual environment installed. Leave the game windowed and move or resize the coach as needed. The coach never requests focus on a recommendation change.
4. Start a single-player Ironclad A0 run in Act 1. Compare the displayed round, energy, hand position (from one), target name and HP. Play a card and verify the previous advice disappears or updates. End turn and check that advice clears. Closing the game should clear advice within about half a second.
5. To uninstall, quit STS2 and move only `Contents/MacOS/mods/SpireCoach` out of the game bundle. A Steam update may require a rebuild and a fresh compatibility check.

The exporter samples at most once every 80 ms. One-way UDP messages to 127.0.0.1 port 47222 carry complete snapshots, with sorted piles and no seed. Other local processes could read or spoof messages. There is no command listener in the game. The coach drops late packets and checks the live version separately before mapping fields to the fixed Stage 2 training schema.

Only normal card plays and ending the turn are ranked. Potions, modal choices, and out-of-combat decisions are excluded. Card features use dynamic variables where available. Conditional effects, unknown content and target-specific previews can differ from the simulator. Percentages represent preference among supplied actions. Check the game before acting.

For diagnostics, look for `[SpireCoach]` in `~/Library/Application Support/SlayTheSpire2/logs/godot.log`. Run `.venv/bin/python python/test_live_coach.py` from the repository for offline checks.
