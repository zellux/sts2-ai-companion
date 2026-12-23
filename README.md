# STS2 AI Companion

An end-to-end reinforcement learning project and live desktop advisor for **Slay the Spire 2** (Windows & macOS, single-player Ironclad).

**End-to-end training is the primary research track.** F5 uses a shared Transformer to play combat and make strategic decisions across all three acts. Start with the [bilingual Wiki](docs/tutorial-rl-from-scratch.html) or [English handbook](docs/tutorial-rl-from-scratch.md). The [matched comparison](docs/tutorial-rl-from-scratch.md#when-does-f5-pull-ahead) tracks both ending floor and victory rate.

The modular training history covers Foundation Stages 1–6 (Stage 3 live testing deferred) and Optimization Iterations 1–11. See [Simulator Evaluation](docs/simulators.md) and the [Roadmap](docs/roadmap.md).

[从《杀戮尖塔》学强化学习](https://zellux.github.io/sts2-ai-companion/) · [Training notes and source archive](docs/training-notes/README.md)

**[F5 research notebook (Chinese)](docs/research.html)** · Start here for the training story, progress through R1757, interactive behavior studies, and the experiment and data index. Open the page locally from this checkout.

[Project TODO](TODO.md) · Ideas to try and questions to investigate.

[Training guidance log](docs/training-notes/README.md) · Round-by-round findings, evidence windows and follow-up checks.

[Terminal 10M training dashboard](docs/training.html) · Historical snapshot. Refresh it with `python3 python/training_snapshot.py` when all ten local training curves and per-round full-game logs are available.

## Play on macOS

[Spire Coach for Apple Silicon](mod/SpireCoach/README.md) supports the Steam v0.111.1 build. The [decision layer](python/coach_decision.py) uses one local end-to-end F5 checkpoint for combat and run choices. It compares visible continuations before recommending a move. It starts in advice mode. Choose automatic control for a single battle or one standard single-player Ironclad A0 run, including visible rewards and route decisions. This Python/Tk client and .NET 9 game adapter are separate from the read-only Stage 3 Avalonia project.

## Current Capabilities

- **Stage 1–2 (Combat RL)**: Ironclad A0 across starter decks and the full 85-card pool (with upgrades), 126 relics, 48 potions, mid-combat `Status::Decision` prompts, and Act 1 Elites & Bosses (`90.4%` blind win rate; `92.7%` Elites, `76.7%` Bosses).
- **Stage 3 (Live Companion)**: Read-only C# Mod + cross-platform `.NET 11` / `Avalonia 12` always-on-top overlay running ONNX Runtime on CPU (`0.226 ms` E2E P95, `120/120` exact Python↔C# Top-3 parity, standalone `osx-arm64` & `win-x64` bundles). The advisor never auto-clicks or modifies saves.
- **Stage 4–6 (Full-Run Macro RL & 3-Act Pipeline)**: Connected `sts2-core::Run` end-to-end across all 3 Acts (`Overgrowth → Hive → Glory → Victory`, `0%` crash/truncation). Blind Act 1 clear rate jumped from `7.1%` (rule combat) → `35.7%` (Stage 4 combat) → **`77.1%`** (Stage 5 Macro RL).
- **Optimization Iterations (1–11 Done)**: Case-by-case Diagnose → Fix → Verify rounds on 100 locked blind 3-Act seeds (`contracts/stage6_3act_seeds.json`). Iterations 1–7 were originally named Stage 7A–7G. Latest (Iteration 11): a learned run-value function, fair macro rollout search in reseeded futures, and 5 rounds of expert iteration distilling the search into the macro (pure Victories on fresh runs `5.6% → 23.5%`). Locked 100-seed blind benchmark: **pure `85% / 59% / 15`** (was `3`) and **with Elite/Boss search `88% / 72% / 28`** (best so far). Next (Iteration 12): Act 3 deck power and the distillation gap (search still adds ~6 Victories on top of the distilled macro). See the handbook for the full table.

## Technical Architecture

- **Training**: Calls Spireborn's Rust `sts2-core` engine directly via a persistent NDJSON bridge (`src/main.rs` ↔ `python/combat.py`), wrapped in Gymnasium-style masked POMDP environments trained with custom PyTorch PPO + GAE.
- **Deployment** has two clients. The current Mac coach uses Python, CPU PyTorch and a .NET 9 adapter. The earlier read-only Stage 3 overlay uses CPU ONNX Runtime and Avalonia.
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
