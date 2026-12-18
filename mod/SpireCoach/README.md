# Spire Coach on Apple Silicon

The v0.111.1 adapter runs in the Steam game under .NET 9. The companion runs separately using the repository Python environment, Tk and CPU ONNX Runtime. This is an independent adapter from the earlier .NET 11 loopback demo.

1. With the game closed and .NET 9 SDK available, run `mod/SpireCoach/install-mac.sh`. For a nonstandard Steam library, set `STS2_APP` to the full path of SlayTheSpire2.app. The installer copies only the plugin and its manifest.
2. Launch through Steam. Review the game's mod notice and enable Spire Coach. Restart if prompted. Check the active profile because the game can switch to separate modded saves.
3. Open `desktop/SpireCoach.command` in Finder with the repo virtual environment installed. Leave the game windowed and move or resize the coach as needed. Use the toolbar to switch between English and Chinese or toggle Always on top. The language choice persists locally.
4. Choose a mode below when the corresponding button becomes available.
5. To uninstall, quit STS2 and move only `Contents/MacOS/mods/SpireCoach` out of the game bundle. A Steam update may require a rebuild and a fresh compatibility check.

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

- **Combat** uses the Stage 2 ONNX model to rank legal card, potion and end-turn candidates. Percentages are policy preferences. The training distribution is Act 1. Later acts, unsupported card effects and conditional previews can reduce quality.
- **Other choices** use the rules in [coach_run.py](../../python/coach_run.py). The adapter exposes actions on recognized reward, map, card selection, event, shop, rest and treasure screens. Special event minigames, new control types and unknown dialogs may require manual intervention. Rules do not provide win probabilities.
- **Transport** uses UDP on 127.0.0.1 port 47222. Snapshots omit seed and draw order. An action names a current candidate by index. The game regenerates legal moves and checks a single-use token and a 300 ms freshness limit. This local protocol does not authenticate the application. Another local process binding the port while the coach is absent could receive snapshots and issue commands. Disable the mod for strictly unassisted play.

## Verification

Inspect `[SpireCoach]` entries in `~/Library/Application Support/SlayTheSpire2/logs/godot.log` and compare with the game's own action and reward records. Run `.venv/bin/python -m unittest discover -s python -p 'test_*coach*.py'` for offline checks. Model parity tests use the optional local Stage 2 fixture.
