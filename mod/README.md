# STS2 Read-Only Exporter Mod & Desktop Companion Setup

This module provides the **strictly read-only** state exporter (`STS2ReadOnlyExporter.dll`) and cross-platform setup checklist for **Windows x64** and **macOS arm64 (Apple Silicon)**.

## Safety & Scope Guarantees
- **Read-only**: Never plays cards, triggers potions, ends turns, or mutates RNG.
- **Single-player only**: `GameVersionGuard` immediately pauses advice (`status: "unsupported"`) in multiplayer sessions, non-Ironclad runs, version drift (`!= sts2-0.111.0`), or >64 candidate actions.
- **No hidden information**: `CombatSnapshotBuilder` sorts `draw_pile`, `discard_pile`, and `exhaust_pile` alphabetically before sending, preventing draw-order leakage.
- **Immediate stale clearing**: Emits `{"event":"clear","reason":"player_acted"}` the instant the player acts or switches combat, and the desktop Companion immediately clears advice on socket disconnect.
- **No game DLLs in repo**: This repository never stores or redistributes STS2 binaries.

---

## 1. Build & Package

### Desktop Companion (Avalonia Always-on-Top Overlay)
```bash
# Build both macOS arm64 and Windows x64 standalone bundles (with bundled ONNX model + protocol)
./desktop/publish.sh osx-arm64 win-x64
```
Outputs:
- **macOS arm64**: `desktop/publish/osx-arm64/STS2Companion`
- **Windows x64**: `desktop/publish/win-x64/STS2Companion.exe`

### Read-Only Mod Library
```bash
dotnet build mod/STS2ReadOnlyExporter/STS2ReadOnlyExporter.csproj -c Release
```
Output: `mod/STS2ReadOnlyExporter/bin/Release/net11.0/STS2ReadOnlyExporter.dll`

---

## 2. Platform Installation & Live Verification Checklist

### macOS arm64 (Apple Silicon)
1. **Install**:
   - Launch `desktop/publish/osx-arm64/STS2Companion` (keep it pinned in a corner of the screen).
   - Copy `STS2ReadOnlyExporter.dll` into your local STS2 mod loader's `mods/STS2ReadOnlyExporter/` directory (using your locally installed STS2 `0.111.0` build).
2. **Offline Loopback Smoke Test (no live game required)**:
   ```bash
   # In Terminal 1: launch STS2Companion (or headless server)
   ./desktop/publish/osx-arm64/STS2Companion
   # In Terminal 2: stream a real Act 1 Boss combat with simulated mid-combat disconnect/reconnect
   PYTHONPATH=python .venv/bin/python -m sts2_rl.stage3_bridge_test stream-demo --seed 20365 --delay 0.4 --test-reconnect
   ```
3. **Live Combat Check**:
   - Start Ironclad Ascension 0 Act 1 (`OVERGROWTH`), windowed or borderless fullscreen.
   - Confirm Top-3 actions show **Policy Preference %** (not win rate) and update in `< 150 ms` (typical `< 1 ms`).
   - Play a card and verify stale advice clears immediately before the next stable decision point.
4. **Reconnect Check**:
   - Close and relaunch `STS2Companion` mid-combat; confirm stale advice clears on disconnect and resumes automatically within ~500 ms after relaunch without restarting STS2.
5. **Uninstall**:
   - Quit `STS2Companion`, delete `desktop/publish/osx-arm64/`, and remove `mods/STS2ReadOnlyExporter/` from your STS2 mod directory.

### Windows x64
1. **Install**:
   - Copy `desktop/publish/win-x64/` to a local folder (e.g. `C:\Tools\STS2Companion\`) and run `STS2Companion.exe`.
   - Copy `STS2ReadOnlyExporter.dll` into your local STS2 mod loader's `mods\STS2ReadOnlyExporter\` directory (`sts2-0.111.0`).
   - No firewall exception is needed — traffic is strictly `127.0.0.1:47221` loopback.
2. **Live Combat & Reconnect Check**:
   - Run STS2 in Borderless Windowed mode so the always-on-top Avalonia window stays visible.
   - Verify Top-3 recommendations, immediate clear on card play / combat end, and automatic reconnect after closing/reopening `STS2Companion.exe`.
3. **Uninstall**:
   - Close `STS2Companion.exe`, remove `C:\Tools\STS2Companion\`, and delete `mods\STS2ReadOnlyExporter\` from your STS2 folder.
