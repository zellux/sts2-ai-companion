# STS2 模拟器调研

2026-12-14。范围为二代单人模式。依据上游 README、部分源码与项目自报测试，仅 Spireborn 做过本机编译和抽样测试。不同版本、角色、难度和搜索预算下的胜率不能直接排名。下文版本号指各项目声明覆盖的版本，玩家实际安装版本待确认。

## 建议先试哪一个

<a id="spireborn"></a>
### 当前选择 · Spireborn

[ullnorse/spireborn](https://github.com/ullnorse/spireborn/tree/4fccb0e1718041f56368b93ffb83af4d0a231eed) 的 README 使用 SpireZero 名称，基线为 v0.111.0。上游自有代码为 MIT，另见其 NOTICE。[现成 Python 接口](https://github.com/ullnorse/spireborn/blob/4fccb0e1718041f56368b93ffb83af4d0a231eed/python/sts2/env.py) 提供批量观测字节、140 位战斗动作空间及掩码，结束时自动重置。适合后期吞吐对照。为了从头学习表示设计，本项目只依赖 [sts2-core](https://github.com/ullnorse/spireborn/tree/4fccb0e1718041f56368b93ffb83af4d0a231eed/crates/sts2-core)，保留终局，自己构造可见字段和候选列表。

- [Rust 适配器](../src/main.rs) 用常驻进程和逐行 JSON 连接 [Python](../python/combat.py)。CombatConfig 支持设置初始状态，legal_actions 枚举候选，apply 推进一步。当前只接受铁甲战士 A0、Overgrowth 遭遇 0–15、初始牌的自定义组合（deck 传牌名列表）、初始 hp、可移除的燃烧之血（no_relic=True）。只处理出牌和结束回合，遇到额外选择或药水动作会报错。
- 输出包含手牌、敌人、意图、状态效果、牌组和牌堆计数。牌组排序后输出，不传抽牌顺序和 RNG。尚未覆盖全部玩家可见信息，也未完成隐藏信息泄漏测试。学习时可参考[上游测试](https://github.com/ullnorse/spireborn/blob/4fccb0e1718041f56368b93ffb83af4d0a231eed/crates/sts2-rl/tests/leak.rs)。
- [本地检查](../python/check.py) 在 macOS arm64、Rust 1.99、Python 3.9.6 上跑通。种子 0–99，遭遇按种子模 16 分配，均匀随机选合法动作。两次单引擎和一次四引擎逐局轨迹摘要相同，每轮 2,174 步、32 胜。单引擎约 2.0–2.5 万步/秒，四引擎约 2.9 万步/秒。包括进程启动、JSON 往返、Python 采样和哈希。四个 Rust 进程由同一 Python 进程的四个线程驱动。样本很短，仅用于冒烟验证，未测模型训练或引擎极限。
- 本地重放只验证确定性。目标客户端版本、真实游戏一致性和 Windows 构建尚待核实。

### 备选与对照

**[Spire Mentor](https://github.com/tfriedel/spire-mentor) 的 sts2-rs。** 它把单场场景、合法动作、逐步推进和真实客户端对照测试放在同一套工程里。这样第一轮学习能集中在观测、奖励和策略优化上。只接引擎，独立写环境和训练循环，已有权重可用于后续对照。

**如果目标客户端是 v0.115.0 public-beta，优先对照 [iRyougi/sts2-sim](https://github.com/iRyougi/sts2-sim)。** 它明确对齐这个版本。若两者都不匹配，仍可在固定旧版本离线学习，实机建议等目标版本回放通过后再开放。不要用“支持某角色”推断该角色所有补丁都可用。

## 候选对比

| 项目 | 可直接利用的能力 | 主要约束与用途 |
| --- | --- | --- |
| [Spire Mentor](https://github.com/tfriedel/spire-mentor) | Rust + PyO3，战斗与整局，PPO、搜索、回放与实机建议示例。自有代码 MIT | README 以 v0.111.1 为主要基线，也列出其他版本的模型。作者报告 2026 年 7 月整局对照 1,232/1,250 一致。需重测本地版本，现成 Steam 创意工坊 Mod 标注仅 Windows |
| [sts2-sim](https://github.com/iRyougi/sts2-sim) | 独立 C# / .NET 9，构建无需游戏。六角色、整局、战斗克隆、可复制 RNG，MIT | v0.115.0 测试版。整局不能深克隆，有[已知差异](https://github.com/iRyougi/sts2-sim/issues?q=is%3Aissue+label%3A%E4%BF%9D%E7%9C%9F%E5%B7%AE%E5%BC%82)。需把异步决策回调包装成 Python 环境 |
| [yizhang-dream/sts2-simulator](https://github.com/yizhang-dream/sts2-simulator) | Python、Gymnasium 整局环境、动作掩码、TCP 桥和回放 | 公开数据来自 2026 年 5 月，后续 v0.111.0 数值修正层未公开。适合练习 Gym API，实机迁移风险高 |
| [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent) | Python 战斗模拟、MaskablePPO、C# 桥，端到端示例 | 适合对照首个训练循环。README 的第一幕战斗胜率不能代表整局，目标版本一致性待核 |
| [SpireNet](https://github.com/YuuLuo/spirenet) | .NET 9 宿主加载玩家的 sts2.dll，训练、评估和权重公开，MIT | v2.1 针对 v0.114.0，v1.1 针对 v0.113.1。上游验证 Windows/Linux，部分搜索依赖 Linux，快速 Rust 引擎未公开。适合同版本基准 |
| [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) | 真实游戏无界面宿主、状态克隆、PPO、信息集搜索、评测种子 | v0.111.0 与 v0.113.1 分目录，另有 v0.114.0 适配。适合研究整局决策与复现实验，需自备游戏并核对 [NOTICE](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/main/NOTICE.md) |
| [Akirakato1 模拟器](https://github.com/Akirakato1/Slay-the-Spire-2-Simulator) | Rust、RL 观测桥、C ABI | 目标补丁 103.2，上游标为开发中。仅参考接口设计 |

## 接入时容易踩的坑

1. [Spire Mentor Python 绑定源码](https://github.com/tfriedel/spire-mentor/blob/HEAD/sts2-rs/crates/sts2-py/src/lib.rs) 中，普通 CombatState 构造器接收 deck 和 relics 却忽略它们。自定义战斗应先试 build_scenario_state，显式传版本，断言初始牌组、遗物、血量与遭遇。用 get_state、legal_actions、apply_step 逐步推进。原始状态需过滤后才可送入模型。
2. sts2-sim 用 IRunDecisionSource 接收决策。备选方案是让常驻 .NET worker 在决策点等待 Python 返回动作，先用本地管道传输，测完再优化。对照真实游戏用默认顺序随机数模式，重键模式只用于分支实验。
3. 真机读状态与训练引擎可以独立选择。[STS2MCP](https://github.com/Gennadiyev/STS2MCP) 给出 Windows 和 macOS 安装说明及 Apple Silicon 数据路径。可借鉴状态读取与打包方式，助手只需单向导出，无需开放游戏控制接口。
4. 固定上游提交、游戏构建号和依赖版本。引入代码或权重前分别核对许可证和第三方声明。仓库不提交游戏 DLL、资源或个人存档。

具体准入测试见[路线图 M0](roadmap.md#m0)。
