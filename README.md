# STS2 AI Companion

An end-to-end reinforcement learning project and live desktop advisor for **Slay the Spire 2** (Windows & macOS, single-player Ironclad).

**Stages 1–6 and Stage 7A (Multi-Act Combat RL) are complete, with exported ONNX packages and locked blind benchmarks.** See [Simulator Evaluation](docs/simulators.md), [Roadmap](docs/roadmap.md), and the step-by-step RL Handbook ([Markdown](docs/tutorial-rl-from-scratch.md) / [Interactive Bilingual HTML Wiki](docs/tutorial-rl-from-scratch.html)).

## Current Capabilities

- **Stage 1–2 (Combat RL)**: Ironclad A0 across starter decks and the full 85-card pool (with upgrades), 126 relics, 48 potions, mid-combat `Status::Decision` prompts, and Act 1 Elites & Bosses (`90.4%` blind win rate; `92.7%` Elites, `76.7%` Bosses).
- **Stage 3 (Live Companion)**: Read-only C# Mod + cross-platform `.NET 11` / `Avalonia 12` always-on-top overlay running ONNX Runtime on CPU (`0.226 ms` E2E P95, `120/120` exact Python↔C# Top-3 parity, standalone `osx-arm64` & `win-x64` bundles). The advisor never auto-clicks or modifies saves.
- **Stage 4–6 (Full-Run Macro RL & 3-Act Pipeline)**: Connected `sts2-core::Run` end-to-end across all 3 Acts (`Overgrowth → Hive → Glory → Victory`, `0%` crash/truncation). Blind Act 1 clear rate jumped from `7.1%` (rule combat) → `35.7%` (Stage 4 combat) → **`77.1%`** (Stage 5 Macro RL).
- **Stage 7 (Optimization Lab — 7A Done, 7B–7D Active)**: Case-by-case optimization on 100 locked blind 3-Act seeds (`contracts/stage6_3act_seeds.json`). Stage 7A lifted standalone Act 2 Hive combat win rate `70.0% → 75.0% (+5.0%)` at `0.205 ms` P95 ONNX latency while pinpointing Act 2/3 Boss power vocabulary gaps and late-game deck scaling as the next bottlenecks.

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
