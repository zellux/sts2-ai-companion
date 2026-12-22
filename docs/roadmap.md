# From Single Combat to Live Desktop Advisor

Progress is gated by explicit verification milestones. The scopes and numbers below define the baseline engineering plan and are refined as game versions, hardware throughput, and ablations evolve.

## Training progress · 17 December 2026

- **Foundation** covers Stages 1–6, with Stage 3 live integration deferred. The engineering milestones below track delivery separately.
- **Optimization** uses numbered iterations. The blind comparison ends at [It-11](tutorial-rl-from-scratch.html#en-s11-intro). [It-12](tutorial-rl-from-scratch.html#en-s7-next) evaluated potion swaps on 6,000 development seeds. [It-13](../experiments/it13_diag/plan.md) is collecting trajectories for a controlled search experiment.
- **End-to-end training** starts F from random weights. The [snapshot](training.html) covers 622,848 games through F5 R880. The [shared-map comparison](tutorial-rl-from-scratch.html#view-comparison) covers frozen checkpoints through R800.

## Two Deliverables, One Shared Decision Protocol

```text
Training  Simulator → Gymnasium → Visible State + Candidates → PyTorch → ONNX Package
Live      Read-Only Mod → Local Pipe → Visible State + Candidates → ONNX Runtime → Overlay
Verify    Real Match Snapshots → Stepwise Replay → Compare State, Mask, Tensors, Top-K
```

- Every decision carries a `snapshot_id`, recording game build, protocol version, phase, player state, enemies and visible intents, hand, public pile multisets, relics, and powers. Unknown draw order is encoded only as unordered counts — excluding internal RNG, seeds, unrevealed intents, and future rewards. Debug metadata is stored separately.
- Each candidate action specifies action type, card instance, target instance, or choice option. Duplicate cards preserve distinct instances and normalize across engines by visible slot and live attributes. `EndTurn` is a normal action. Forced mid-combat choices (`Status::Decision`) are standalone decisions that never reuse prior-frame candidates.
- The model scores every candidate dynamically and masks padded slots with `-1e9` before softmax. Candidate overflow, unknown mechanics, or empty non-terminal action lists are logged and halt recommendations rather than silently truncating. The UI renders only the current snapshot and labels policy probabilities honestly (never as win rates).
- Model packages bundle `model.onnx`, vocabularies, normalization scales, tensor specs, supported versions/scenarios, SHA-256 checksums, and parity test cases. Training checkpoints separately retain optimizer state, RNG state, config, and git revision.

For a measured example of how historical rewards can restrict later search, see the [Act 1 card removal diagnostic](../experiments/it12_diag/removal_bias.md).

<a id="m0"></a>
## M0 · Verify Simulator Viability

Completed local Spireborn build, custom scenario checks, 100-fight random rollouts, and deterministic replay verification.

1. Pin the target game build and simulator commit per [Simulator Evaluation](simulators.md). Verify minimal bindings on macOS arm64 first without installing unused upstream UI tools.
2. Build three Ironclad A0 Act 1 smoke scenarios covering single-target, multi-target, and reshuffle. Mutate one card and one relic and assert state changes. Run 100 fixed-seed random-legal fights twice and assert bit-identical trajectories and outcomes.
3. Measure single-worker and 4-worker steps/sec, reset latency, and peak memory (pure engine vs Python encoding) to estimate training wall-clock time.
4. Build a read-only state recorder early to collect ≥10 live combats on the same game build and verify hand, HP, block, energy, intents, and legal actions step-by-step.

**Exit gate**: Deterministic replay on fixed inputs, zero illegal actions or hangs, and no unexplained rule drift on supported encounters.

## M1 · Define What "Playing Well" Means

Learn MDP formulation, partial observability (POMDP), returns, and evaluation hygiene. Implement `reset(seed)`, `step`, strict action masking, combat logs, and deterministic replay. Separate natural `terminated` outcomes from step-cap `truncated` endings. Build two baselines: Random Legal and Lethal-First + Intent-Blocking Heuristic.

Lock disjoint `train`, `dev`, `test`, and `unseen_encounters` seed splits. Evaluate every policy on identical seeds, reporting win rate, HP lost on wins, death rate, truncation rate, average decision count, and first failure step.

## M2 · Train the First Combat Policies

Learn policy gradients, value functions, advantage estimation, and PPO. Start with hand-written REINFORCE on a single encounter to verify gradient flow and mask invariance, benchmark against SB3 `MaskablePPO`, and implement custom PyTorch PPO + GAE. Use a lightweight candidate-scoring MLP where state + candidate features score each action while the value head reads state only.

Start with pure sparse terminal rewards (`+1` win / `-1` loss, `0` intermediate), bootstrap value on truncation, then ablate HP-loss penalties while checking for reward hacking or stalling. Monitor entropy, KL, explained variance, and sampling throughput.

**Exit gate**: Train 3 random seeds, pick configuration on `dev`, and report paired win-rate deltas with 95% bootstrap CIs on 500 blind test fights against both baselines (plus paired HP-loss delta on mutual wins once win rate saturates).

## M3 · Live Advisor on Windows and macOS

Learn ONNX export and cross-runtime parity. Build a C# + Avalonia standalone always-on-top overlay packaged for Windows x64 and macOS arm64. A read-only Mod streams snapshots at stable decision points; the desktop app runs CPU ONNX inference and displays up to Top-3 actions, targets, and probabilities, immediately clearing stale recommendations on disconnect, turn change, or player input.

**Exit gate**: Verify ≥100 real snapshots for exact Python↔C# tensor, mask, and Top-3 parity (auditing floating-point near-ties separately). Verify install, live combat, reconnect, and uninstall on both OSes with post-warmup P95 latency < 150 ms. No auto-play and no multiplayer in v1.

## M4 · Scale to Full Runs & Optimization Lab

First hold out-of-combat choices fixed to a rule heuristic to isolate how combat policies (HP preservation & potion conservation) lift Act 1 clear rate. Progressively unlock card drafting/skipping, map pathing, rest sites, shops, and events — benchmarking each tier on identical blind seeds — before extending to all 3 Acts, multi-act combat fine-tuning, determinized Information-Set Search, `?` event & Boss power semantics, higher Ascensions, and additional characters.

Always report pure-policy vs search-augmented win rates and latency separately so test-time compute is never conflated with model quality.

## Deferred idea · LLM-assisted card synergy discovery

Recorded 22 December 2026. Low priority, unscheduled. Can a reverse curriculum help the policy learn profitable card interactions it currently misses?

1. Strip human-written strategy fields from the 85 Ironclad cards before giving them to the LLM. Exclude relics from this pilot.
2. Ask the LLM to generate about 100 interaction hypotheses, each specifying trigger conditions, action order and target selection.
3. Verify each proposed mechanic in the Mac Studio simulator. Separately, use independent randomized continuations to estimate the benefit of playing the sequence.
4. Select 10 verified combinations the current policy misses and for which continuations show clear room for improvement.
5. Allocate 10–20% of the RTX 4090 training budget to reverse curriculum training on those combinations.
6. Compare standard PPO, the current F9 approach and the proposed curriculum under equal compute budgets.

## Repository Layout

| Directory | Responsibility |
| --- | --- |
| `contracts/` | Snapshot schemas, action protocols, model manifests, and locked seed splits |
| `python/` | Simulator adapter, environments, baselines, PPO trainers, evaluators, ONNX exporters |
| `mod/` | In-game read-only state exporter and version check |
| `desktop/` | Local C# ONNX Runtime inference, Avalonia overlay, and cross-platform packaging |
| `experiments/` | Evaluation reports, exported ONNX model packages, and ablation summaries |

Change one major variable per experiment and record hypothesis, budget, metrics, failure replays, and next action.
