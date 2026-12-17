# STS2 AI Companion

An end-to-end reinforcement learning project and live desktop advisor for **Slay the Spire 2** (Windows & macOS, single-player Ironclad).

**Foundation Stages 1–6 are complete (Stage 3 live client test deferred), and Optimization Iterations 1–9 are done, with exported ONNX packages and locked blind benchmarks.** See [Simulator Evaluation](docs/simulators.md), [Roadmap](docs/roadmap.md), and the step-by-step RL Handbook ([Markdown](docs/tutorial-rl-from-scratch.md) / [Interactive Bilingual HTML Wiki](docs/tutorial-rl-from-scratch.html)).

[Terminal 10M training dashboard](docs/training.html) · Open the saved HTML locally for round metrics and strategy changes. Refresh the snapshot with `python3 python/training_snapshot.py` when all ten local training curves and per-round full-game logs are available.

## Current Capabilities

- **Stage 1–2 (Combat RL)**: Ironclad A0 across starter decks and the full 85-card pool (with upgrades), 126 relics, 48 potions, mid-combat `Status::Decision` prompts, and Act 1 Elites & Bosses (`90.4%` blind win rate; `92.7%` Elites, `76.7%` Bosses).
- **Stage 3 (Live Companion)**: Read-only C# Mod + cross-platform `.NET 11` / `Avalonia 12` always-on-top overlay running ONNX Runtime on CPU (`0.226 ms` E2E P95, `120/120` exact Python↔C# Top-3 parity, standalone `osx-arm64` & `win-x64` bundles). The advisor never auto-clicks or modifies saves.
- **Stage 4–6 (Full-Run Macro RL & 3-Act Pipeline)**: Connected `sts2-core::Run` end-to-end across all 3 Acts (`Overgrowth → Hive → Glory → Victory`, `0%` crash/truncation). Blind Act 1 clear rate jumped from `7.1%` (rule combat) → `35.7%` (Stage 4 combat) → **`77.1%`** (Stage 5 Macro RL).
- **Optimization Iterations (1–10 Done)**: Case-by-case Diagnose → Fix → Verify rounds on 100 locked blind 3-Act seeds (`contracts/stage6_3act_seeds.json`). Iterations 1–7 were originally named Stage 7A–7G. Latest (Iteration 10): 1.15M-fight deck × relic combination study (relics dominate; no card+card synergy; Strength sources stack sub-additively), an Act 3 Boss potential for the macro on the frozen It-09 combat, and a clairvoyant-search ceiling showing the Act 3 wall is deck building (`13.7% → 29.4%` even when the future is known). Locked 100-seed blind benchmark: **pure `91% / 59% / 3`** and **with Elite/Boss search `95% / 65% / 9` (best so far)**. Next (Iteration 11): pure Victories have been flat at ~5% for four iterations, so the method changes to a learned run-value function + macro-level search + distillation. See the handbook for the full table.

## Technical Architecture

- **Training**: Calls Spireborn's Rust `sts2-core` engine directly via a persistent NDJSON bridge (`src/main.rs` ↔ `python/combat.py`), wrapped in Gymnasium-style masked POMDP environments trained with custom PyTorch PPO + GAE.
- **Deployment**: A read-only C# Mod streams visible state and legal actions over local loopback/pipe; the standalone desktop overlay runs CPU ONNX Runtime with zero Python or GPU dependencies.
- **Verification**: Cross-runtime snapshot tests verify identical state encoding, action masks, and Top-3 action rankings between Python and C#.

## Running Offline Experiments

Requires Rust 1.99+ and Python 3.9+ (or `.venv` with `uv`). On first setup, clone and pin `third_party/spireborn` (skip the first two lines if already checked out):

```sh
git clone https://github.com/ullnorse/spireborn.git third_party/spireborn
git -C third_party/spireborn checkout --detach 4fccb0e1718041f56368b93ffb83af4d0a231eed
cargo build --release --locked
python3 python/check.py
```

Quick interactive combat smoke test from `python/`:

```python
from combat import Combat

with Combat() as env:
    state = env.reset(seed=0, encounter=0)
    print(state["hand"], state["actions"])
    after = env.step(1)
    print(after["energy"], after["enemies"])
```

`step(index)` takes an index into the latest `state["actions"]` list (re-read every step). A `play` action specifies hand `slot` and enemy `target` (`None` when untargeted). Terminal statuses are `"won"` and `"lost"`. See [Simulator Notes & Benchmarks](docs/simulators.md#spireborn).
