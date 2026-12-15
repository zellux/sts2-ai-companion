# AGENTS.md

本项目是《杀戮尖塔 2》（STS2）强化学习实战与实机建议助手工程。在此仓库中协作时遵循以下约定：

## Git 提交规范
- **主动、合理粒度地 commit**：每完成一个逻辑独立、已验证通过的功能模块、阶段实验或文档更新后，**主动拆分并提交合理的 atomic commits，不要等用户提醒再做**。
- **按职责拆分 commit**：例如桥接/引擎改动、契约与环境、模型与训练代码、实验报告与 ONNX 模型包、Wiki/文档更新分别提交；使用清晰的 conventional commit 信息（`feat(...)` / `fix(...)` / `chore(...)` / `docs(...)`）。
- **禁止提交大体积中间产物**：`.pt` / `.zip` 训练 checkpoint、游戏 DLL、个人存档、`.venv/`、`/target/`、`/third_party/spireborn/` 等均保持在 `.gitignore` 中，只提交轻量的评测报告（JSON/Markdown）与导出的 ONNX 模型包。

## 验证门禁
- 修改 `src/main.rs` 或 `python/combat.py` 后，提交前必须验证 `cargo build --release --locked` 与 `.venv/bin/python python/check.py` 通过（不破坏 Stage 1 兼容）。
- 修改 `docs/tutorial-rl-from-scratch.html` 后，提交前验证 DOM ID、目录锚点与内嵌 JS 语法无误（`node --check`）。

## Wiki / 教程维护规范
- 实战教程同步维护 [docs/tutorial-rl-from-scratch.md](docs/tutorial-rl-from-scratch.md) 与交互式网页版 [docs/tutorial-rl-from-scratch.html](docs/tutorial-rl-from-scratch.html)。
- 顶部始终维护全局多阶段路线状态；每推进并完成一个新阶段，按「**阶段导读（Training Data 是什么 × 模型/算法技术是什么） → 架构与工程细节 → 完整 Loss 函数、Update 训练过程与日志排错 → 实测数据与实盘抽检 → ONNX 导出验证**」的结构补充进 Wiki。
