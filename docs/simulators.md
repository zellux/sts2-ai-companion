# STS2 Simulator Evaluation

Date: 2026-12-14. Scope: Slay the Spire 2 single-player mode. Based on upstream READMEs, source inspection, and self-reported tests; only Spireborn was compiled and benchmarked locally. Win rates across different patches, characters, Ascensions, and search budgets are not directly comparable.

## Recommended Primary Engine

<a id="spireborn"></a>
### Current Selection · Spireborn

[ullnorse/spireborn](https://github.com/ullnorse/spireborn/tree/4fccb0e1718041f56368b93ffb83af4d0a231eed) (README title: SpireZero) targets `sts2 v0.111.0` (MIT license for upstream code; see its NOTICE). Its [built-in Python interface](https://github.com/ullnorse/spireborn/blob/4fccb0e1718041f56368b93ffb83af4d0a231eed/python/sts2/env.py) exposes batched byte observations, a 140-slot action space with masks, and auto-reset. To learn representation and protocol design from first principles, this project depends directly on [sts2-core](https://github.com/ullnorse/spireborn/tree/4fccb0e1718041f56368b93ffb83af4d0a231eed/crates/sts2-core), preserving terminal states and building explicit visible snapshots and dynamic candidate lists.

- **Rust Bridge (`src/main.rs`)**: Persistent process communicating with [python/combat.py](../python/combat.py) over line-delimited JSON. Supports `CombatConfig` custom loadouts (`deck`, `relics`, `potions`, `hp`, `max_hp`, `max_energy`), `legal_actions`, live `card_preview`, `Status::Decision` choices, full 3-Act `sts2-core::Run` execution, and determinized `Combat::determinize` search branches across all 80 encounters in `ALL_ACTS`.
- **POMDP Visibility Hygiene**: Outputs hand, enemies, intents, powers, relics, potions, and sorted pile multisets — never draw-pile order or internal RNG. Reference [upstream leak tests](https://github.com/ullnorse/spireborn/blob/4fccb0e1718041f56368b93ffb83af4d0a231eed/crates/sts2-rl/tests/leak.rs).
- **Local Smoke Benchmark ([python/check.py](../python/check.py))**: Verified on macOS arm64, Rust 1.99, Python 3.9–3.12. Seeds `0–99` (`encounter = seed % 16`), uniform random legal actions: two single-engine runs and one 4-engine run produce identical per-fight trajectory hashes (`2,174` steps, `32/100` wins), reaching `~14K–25K` steps/sec single-engine and `~20K–29K` steps/sec across 4 threads (including JSON round-trip and hashing).

### Alternatives & Reference Projects

- **[Spire Mentor](https://github.com/tfriedel/spire-mentor) (`sts2-rs`)**: Combines combat/run simulation, PPO, search, replay, and real-client parity checks in one Rust + PyO3 stack. Useful as a reference baseline.
- **[iRyougi/sts2-sim](https://github.com/iRyougi/sts2-sim)**: Prioritize if targeting `v0.115.0 public-beta`. Always validate live client parity on the exact patch before enabling live recommendations.

## Candidate Comparison

| Project | Directly Usable Capabilities | Key Constraints & Role |
| --- | --- | --- |
| [Spire Mentor](https://github.com/tfriedel/spire-mentor) | Rust + PyO3, combat & full-run, PPO, search, replay, live advisor examples (MIT) | Baseline `v0.111.1`; author reports `1,232/1,250` full-run parity; Steam Workshop Mod marked Windows-only |
| [sts2-sim](https://github.com/iRyougi/sts2-sim) | Standalone C# / .NET 9 (no game DLLs needed), 6 characters, full-run, combat clone, reproducible RNG (MIT) | Targets `v0.115.0` beta; full-run cannot deep-clone; async decision callback needs Python wrapper |
| [yizhang-dream/sts2-simulator](https://github.com/yizhang-dream/sts2-simulator) | Python Gymnasium full-run env, action masks, TCP bridge, replay | Public data from May 2026; later `v0.111.0` balance patches unpublished |
| [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent) | Python combat sim, MaskablePPO, C# bridge, end-to-end sample | Useful training-loop reference; Act 1 combat rate does not reflect full-run parity |
| [SpireNet](https://github.com/YuuLuo/spirenet) | .NET 9 host loading user's `sts2.dll`, training/eval/weights public (MIT) | `v2.1` targets `v0.114.0`, `v1.1` targets `v0.113.1`; fast Rust engine not open-sourced |
| [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) | Headless real-game host, state cloning, PPO, infoset search, eval seeds | Supports `v0.111.0`/`v0.113.1`/`v0.114.0`; requires local game install and NOTICE compliance |
| [Akirakato1 Simulator](https://github.com/Akirakato1/Slay-the-Spire-2-Simulator) | Rust, RL observation bridge, C ABI | Targets patch `103.2` (in development); interface reference only |

## Integration Pitfalls to Watch

1. In Spire Mentor's Python bindings, default `CombatState` constructors ignore passed `deck`/`relics`; custom scenarios require `build_scenario_state` with explicit assertions on initial state.
2. In `sts2-sim`, `IRunDecisionSource` is callback-driven; keep sequential RNG for real-game parity and use re-keyed RNG only for branching experiments.
3. Live state extraction can be chosen independently from the training simulator. [STS2MCP](https://github.com/Gennadiyev/STS2MCP) documents Windows/macOS install paths and Apple Silicon data directories; our companion strictly uses one-way read-only export.
4. Always pin upstream commits, game build versions, and dependency lockfiles. Verify licenses/NOTICE files and never commit game DLLs, assets, or personal saves.

See [Roadmap M0](roadmap.md#m0) for concrete admission gates.
