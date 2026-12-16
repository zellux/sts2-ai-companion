# AGENTS.md

This repository is the **Slay the Spire 2 (STS2) AI Companion** reinforcement learning & live desktop advisor project. Follow these conventions when collaborating in this repo:

## Documentation Language
- **All local Markdown documentation must be written in English**, including `AGENTS.md`, `README.md`, `docs/*.md`, and `experiments/**/*.md`.
- The interactive web Wiki ([docs/tutorial-rl-from-scratch.html](docs/tutorial-rl-from-scratch.html)) remains bilingual (Chinese / English toggle), with Chinese game terminology aligned to official STS2 Simplified Chinese (`zhs`) names.

## Git Commit Discipline
- **Commit proactively at reasonable granularity**: Whenever a logically independent, verified module, stage experiment, or documentation update is finished, **split and commit clean atomic commits proactively without waiting to be asked**.
- **Split commits by responsibility**: Keep bridge/engine edits, contracts & environments, model & training code, evaluation reports & ONNX packages, and Wiki/docs updates in separate commits using clear conventional commit messages (`feat(...)`, `fix(...)`, `chore(...)`, `docs(...)`).
- **Never commit large intermediate artifacts**: Training checkpoints (`.pt` / `.zip`), game DLLs, personal saves, `.venv/`, `/target/`, and `/third_party/spireborn/` stay gitignored; commit only lightweight evaluation reports (JSON/Markdown) and exported ONNX model packages.

## Verification Gates
- After modifying `src/main.rs` or `python/combat.py`, verify both `cargo build --release --locked` and `.venv/bin/python python/check.py` pass before committing (preserving Stage 1 backward compatibility).
- After modifying `docs/tutorial-rl-from-scratch.html`, verify zero duplicate DOM IDs, matching tabs/views, `.code-wrap` around every `<pre>`, valid Glossary `data-term` keys, and clean inline JS syntax (`node --check`) before committing.

## Wiki / Tutorial Maintenance
- Keep the Markdown handbook ([docs/tutorial-rl-from-scratch.md](docs/tutorial-rl-from-scratch.md)) and interactive bilingual web Wiki ([docs/tutorial-rl-from-scratch.html](docs/tutorial-rl-from-scratch.html)) synchronized.
- Maintain the global 7-stage roadmap (including Stage 7 sub-areas) at the top; whenever a stage or sub-area finishes, document: **Stage Overview (Training Data × Modeling/Algorithm Tech) → Architecture & Engineering Details → Loss, Update Loop & Debugging Diary → Benchmarks & Replays → ONNX Export Parity**.
