# Desktop coach design

[Open the offline prototype](coach.html). Only the right column ships in the desktop app. The scene selector is a review tool. Cases 1 and 113 (zero-based) in [the parity set](../contracts/stage2_parity_120.json) supply the visible facts and Stage 2 rankings. The examples use hand-written teaching text. No browser inference or game connection is required.

## Player experience

Start with single-player Ironclad A0, Act 1. Use the existing Avalonia window on Windows x64 and Apple Silicon macOS. Default to a movable, pinnable 380 DIP sidebar beside a windowed game. Preserve focus on updates. Allow scrolling on short screens and keep the primary move visible when comparisons expand.

- Compact mode shows health, block, energy, intent, one action and its target. Number hand positions from one. Distinguish identical enemies by visible position and HP. Recompute after each choice.
- Teaching mode adds one tradeoff and two alternatives when available. Compare the same state under a different choice. Explain close calls without claiming a unique best move. Policy percentages cover all legal actions, so the displayed subset may total less than 100%.
- During resolution, clear both HUD and advice. Distinguish waiting for a connection, resolving a move, unsupported state and combat end. Show the reason and recover only from a fresh valid snapshot. Keep latency and version details in diagnostics.

## Implementation boundaries

1. **Game integration** — Implement the missing [ICombatReflectionAdapter](../mod/STS2ReadOnlyExporter/CombatSnapshotBuilder.cs) and loader entry point against a locally installed compatible game. The exporter library alone cannot observe a running game. On the game thread, capture only visible state and legal choices at stable prompts. Include hand slots, target identities and previews. Sort pile contents and exclude RNG. Verify Act and ascension explicitly alongside the existing version, character, multiplayer and action-count guards.
2. **Transport** — Keep combat-v1 over loopback TCP on 127.0.0.1 port 47221. Queue immutable snapshots off the game thread. Send clear on action start and scene exit. On the desktop, track connection generation, combat ID and snapshot ID together. Invalidate outstanding work on clear, disconnect or replacement. Reject late results even when a new combat reuses a snapshot number.
3. **Policy** — Reuse Stage2Encoder and OnnxAdvisor in desktop/STS2Companion.Core. Rank masked actions on CPU and retain their original indices for evidence lookup. Publish the first move immediately. For rewards, shops, paths and rest sites, introduce typed scene payloads and validate a matching full-run model and encoder against Python before enabling each scene. A combat prompt from a potion is distinct from a post-combat reward.
4. **Teaching** — Add an evidence builder in Core consuming the same snapshot and ranked indices. Return action ID, target, cost, preview values, relevant enemy intents, assumptions and alternative ID. For case 1, compare Strike's 6 preview damage with Defend's 5 block against 4 incoming damage. Only calculate exact HP loss when all modifiers and triggers are supported. Otherwise show previews or omit the claim. Keep policy preferences separate from rule-derived consequences. A later language model can paraphrase verified facts asynchronously. Reject unsupported numbers, stale replies and changed actions. Keep templates as fallback.
5. **Optional future control** — Keep the exporter and advisor read-only. A separate opt-in single-player executor could accept a snapshot identity and legal action ID, revalidate both in game, perform one move and wait for a fresh observation. Stop on mismatch, manual input, disconnect or emergency stop. No execution endpoint in this release.

## First live milestone

Replay the [stream demo](../mod/README.md) through the desktop app first. Then compare real captures with the game UI for duplicate cards, multiple targets, potion prompts and turn endings. Check rejection of unsupported versions and stale responses during reconnect. On each OS test window scaling, pinning, focus and borderless mode. Measure stable prompt to painted recommendation with a p95 goal below 150 ms. Record live results separately from offline ONNX parity.
