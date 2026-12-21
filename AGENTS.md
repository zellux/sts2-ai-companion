# AGENTS.md

This repository is the **Slay the Spire 2 (STS2) AI Companion** reinforcement learning & live desktop advisor project. Follow these conventions when collaborating in this repo:

## Documentation Language
- **All local Markdown documentation must be written in English**, including `AGENTS.md`, `README.md`, `docs/*.md`, and `experiments/**/*.md`.
- The interactive web Wiki ([docs/tutorial-rl-from-scratch.html](docs/tutorial-rl-from-scratch.html)) remains bilingual (Chinese / English toggle), with Chinese game terminology aligned to official STS2 Simplified Chinese (`zhs`) names.

## Training guidance log
- Keep English training notes in `docs/training-notes/`. Start each title with the run and the latest completed round at the time of the summary, for example `# F7 R200 · Why policy updates stopped early`. Use the last saved checkpoint, even if the next round is already collecting. Use R0 for initialization.
- Under the title, record the date and time with UTC offset, the inclusive evidence windows with run IDs, and any parent or comparison checkpoint. If rounds restart, name the run version or arm and its parent so that two runs with the same round numbers remain distinguishable. Mark missing historical information as unknown.
- Separate observations, interpretation and next checks. Link supporting evidence and add a dated row to the chronological index in `docs/training-notes/README.md`. Preserve earlier snapshots when adding later findings.

## Training notes and blog ownership
- Any training, simulator, optimization or evaluation thread can drop a standalone English Markdown note in [docs/training-notes/](docs/training-notes/README.md). Use a unique date, run and topic in the filename. No coordinator, numbering, shared index edit or approval is needed. Link the evidence and distinguish observations from hypotheses. Keep reports in experiments/ and continue the Wiki and handbook work below.
- Only the dedicated blog thread selects, checks and rewrites material for the Chinese long-form article in [docs/research.html#story](docs/research.html#story). Preserve chapter anchors. Other threads leave the article alone. The existing Chinese Markdown draft is a frozen historical source. Do not maintain a second copy.
- Follow the [blog writing style](docs/AGENTS.md#writing-style). Keep hypotheses distinct from conclusions and report what changed after a fix or retest.
- Keep notes lightweight. Never include private exports, raw snapshots, personal saves or checkpoints.

## Game Card References
- Use the shared [STSRefs card preview](docs/refs/README.md) wherever cards appear in HTML, including blog posts, reports, tables, and interactive charts. In the Wiki, reuse the existing `data-term` integration. Follow [the working example](docs/refs/index.html).
- For local HTML, load `docs/refs/refs.css` in the head, then `docs/refs/local.js` **before** `docs/refs/refs.js` at the end of the body. Adjust paths relative to the page. STSRefs reads `window.STSLocal` once at startup. Loading only `refs.js` gives text and category icons even when local card art exists.
- Use `<span data-sts="Inflame">Inflame</span>` with the catalog key and a readable fallback. Call `STSRefs.mount(container)` after inserting dynamic content. For native dropdowns, show the selected card preview beside the control. In plain Markdown, use readable card names.
- Extend the shared bilingual catalog for missing cards. Include the actual effect in the fallback description. If the local overlay is missing or predates new cards, refresh it with `python3 docs/refs/export.py` when the game and Pillow are available. Keep private exports out of Git and published bundles. Preserve the public text fallback.

## Git Commit Discipline
- **Commit proactively at reasonable granularity**: Whenever a logically independent, verified module, stage experiment, or documentation update is finished, **split and commit clean atomic commits proactively without waiting to be asked**.
- **Split commits by responsibility**: Keep bridge/engine edits, contracts & environments, model & training code, evaluation reports & ONNX packages, and Wiki/docs updates in separate commits using clear conventional commit messages (`feat(...)`, `fix(...)`, `chore(...)`, `docs(...)`).
- **Never commit large intermediate artifacts**: Training checkpoints (`.pt` / `.zip`), game DLLs, personal saves, `.venv/`, `/target/`, and `/third_party/spireborn/` stay gitignored; commit only lightweight evaluation reports (JSON/Markdown) and exported ONNX model packages.

## Verification Gates
- For HTML card references, test a rendered page in a browser before committing. Hover, focus, and tap or click a card. Check that `#sts-ref-tip` shows the localized effect and that `img.sts-thumb` loads when local art is available. Repeat after changing a dynamic selection. Check the fallback without `local.js`. Syntax checks and matching catalog keys alone cannot catch a missing asset script.
- After modifying `src/main.rs` or `python/combat.py`, verify both `cargo build --release --locked` and `.venv/bin/python python/check.py` pass before committing (preserving Stage 1 backward compatibility).
- After modifying `docs/tutorial-rl-from-scratch.html`, verify zero duplicate DOM IDs, matching tabs/views, `.code-wrap` around every `<pre>`, valid Glossary `data-term` keys, and clean inline JS syntax (`node --check`) before committing.

## Wiki / Tutorial Maintenance
- Keep the Markdown handbook ([docs/tutorial-rl-from-scratch.md](docs/tutorial-rl-from-scratch.md)) and interactive bilingual web Wiki ([docs/tutorial-rl-from-scratch.html](docs/tutorial-rl-from-scratch.html)) synchronized.
- Maintain the global roadmap at the top with two tracks: **Foundation** (Stages 1–6, each adding a capability; Stage 3 deferred) and **Optimization** (numbered `Iteration N`, short `It-NN`; former Stage 7A–7G = Iterations 1–7). Never add new letter-suffixed stages (no 7H). New iteration code goes in `python/sts2_rl/optim/itNN_*.py` and results in `experiments/itNN_*`; old `stage7_opt/` and `experiments/stage7*_` paths stay as history. Whenever a stage or iteration finishes, document: **Stage Overview (Training Data × Modeling/Algorithm Tech) → Architecture & Engineering Details → Loss, Update Loop & Debugging Diary → Benchmarks & Replays → ONNX Export Parity**.

## Model input integrity
- Treat an unexpected Unknown, missing required field or unrecognized simulator identifier as a data contract defect. Capture a reproducer, fix the shared mapping and add a regression test before resuming affected training. Distinguish legitimate values such as the map's Unknown node from encoder fallbacks.
- For F7 and subsequent training, verify the compiled simulator registries and checkpoint input version before rollout. Check every decision in every worker, including unchosen candidates, deck, piles, hand, powers and enum fields. Report checked decisions and errors per batch. Reject faulty rollouts before optimization and retain the last good checkpoint. Live inference must warn and record a local snapshot on first occurrence. Never commit raw snapshots.
- Preserve historical indices. Test policy and value parity, AdamW moments and resume when changing input layouts. Document explicit legacy modes and intentional fallback channels.
