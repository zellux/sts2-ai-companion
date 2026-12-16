# 手把手用《杀戮尖塔 2》从零写一个强化学习战斗 AI（Wiki · Stage 1–6 + 7A / 共 7 阶段）

> 本文是整套 STS2 强化学习项目的演进式实战 Wiki。哪怕你**不懂强化学习（RL）**，也能从下面的「玩家视角全景图」看懂每个阶段在游戏里达到了什么实际战绩、我们到底教了 AI 什么游戏策略；想深挖代码、Loss、排错与 ONNX 推理则可继续往下读。
>
> 交互式双语网页版见 [`docs/tutorial-rl-from-scratch.html`](tutorial-rl-from-scratch.html)。

---

## 全局路线：7 个阶段与玩家视角策略总览

- **能力建设**沿 Stage 1–6 阅读，从[单场战斗](tutorial-rl-from-scratch.html#stage1-overview)到[实机助手](tutorial-rl-from-scratch.html#stage3-overview)，再到[三幕整局](tutorial-rl-from-scratch.html#stage6-overview)。
- **胜率优化**可直接看 [Stage 5 一幕通关率对照](tutorial-rl-from-scratch.html#s5-ch1)、[Stage 6 三幕基线](tutorial-rl-from-scratch.html#s6-ch1)和 [7A 多幕微调结果](tutorial-rl-from-scratch.html#s7a-results)。单场战斗胜率与三幕通关率分开看。
- **资料**收录 RL 工程实战手册与术语速查表。

| 阶段 | 状态 | 游戏里达到的实际效果 | 玩家视角：到底教了 AI 什么游戏策略？ |
| --- | --- | --- | --- |
| **Stage 1 · 初始卡组练基本功** | **已完成 ✓** | 铁甲战士初始 10 张牌打第一幕 16 种普通怪：**500 场盲测 100.0% 全胜**，平均仅掉 **6.2 血**（比手写规则省 9.3 血）。 | 最核心的单场出牌直觉：先挂痛击易伤再打输出、该叠甲还是抢血斩杀、多怪先集火谁，以及赢的同时尽量少掉血。 |
| **Stage 2 · 全卡池与精英 Boss** | **已完成 ✓** | 放开全部 85 张红卡（含升级）、126 遗物、48 药水、残血开局与精英/Boss：**600 场盲测总胜率 90.4%**（精英 **92.7%**、Boss **76.7%**）。 | 复杂构筑联动（力量/格挡/抽牌/消耗）、战斗中「选一张牌升级/弃掉/消耗」弹窗决策，以及残血硬仗什么时候交药水。 |
| **Stage 3 · 实机悬浮建议窗** | **已完成 ✓** | 只读 C# Mod + 桌面置顶小窗（macOS arm64 / Windows x64 双端打包）：**0.226 ms** 给出 Top-3 推荐，120 份实盘快照 Python↔C# **100% 一致**。 | 不教新策略，把 AI 变成游戏旁的实时副驾驶：你正常手打，它在角落实时给 Top-3 出牌建议，不改存档不自动代打。 |
| **Stage 4 · 第一幕整局桥接** | **已完成 ✓** | 接通完整第一幕流程（Neow/地图/战斗/奖励/营火/商店/Boss）；规则宏观下，140 盲测通关率从 **7.1% → 19.3% → 35.7%**。 | 跨战斗算大账：打小怪不能乱掉血，且小怪房严格憋药水留给精英与 Boss。 |
| **Stage 5 · 宏观决策 RL** | **已完成 ✓** | 同 140 盲测种子，AI 自己管选牌、路线、营火与商店后，第一幕整局通关率暴涨至 **77.1%（+41.4%）**，卡组瘦身到 ~16 张。 | 真正的大局观：克制抓牌果断跳过、看血量挑精英或营火路线、营火回血/锻造权衡与商店囤药水。 |
| **Stage 6 · 三幕全流程打通** | **已完成 ✓** | 完整跑通三幕 51 层（Overgrowth → Hive → Glory → 终局），**0% 崩溃/卡死**，锁定 100 粒三幕盲测种子（过一幕 70%、过二幕 5%–6%、三幕全通 0%–1%）。 | 先把完整三幕流程跑稳，并拍 X 光精准揪出二幕 65% 阵亡的原因：没练过二/三幕新怪 + 进二幕平均只升级 0.5 张牌。 |
| **Stage 7 · 专项优化实验室** | **进行中（7A ✓）** | 拆成 **7A / 7B / 7C / 7D** 四个子方向，全部在同一套 100 三幕盲测种子上逐项测净增益。 | 像职业玩家复盘一样，把剩余短板拆开逐项补齐（见下方子方向表）。 |

### Stage 7 专项优化子方向（7A / 7B / 7C / 7D）

| 子方向 | 状态 | 玩家视角：要教 AI 补哪块短板？ | 当前实测效果 |
| --- | --- | --- | --- |
| **7A · 多幕战斗加练** | **已完成 ✓** | 把战斗 AI 丢进二幕巢穴与三幕荣耀的 38 种新怪和 4 费卡组里特训，同时不忘记一幕基本功。 | 独立二幕巢穴胜率 **70.0% → 75.0%（+5.0%）**，一幕稳住 **89.0%**；三幕整局过二幕仍停在 **5%–8%**，暴露出更深瓶颈（见文末 7A 章节）。 |
| **7B · 关键回合多步前瞻** | 引擎就绪 · 下一项 | 遇到难打的精英/Boss 不再一眼拍脑袋，在脑子里假设洗牌往后多算 2–3 步再挑最稳路线。 | 已在第一幕提前验通：210 场 Boss **+11.4%**，第一幕整局 **77.1% → 86.4%**；即将上 100 三幕种子测净增益。 |
| **7C · 读懂 `?` 事件与 Boss 机制** | 规划中 | 给 AI “配眼镜”：读懂 `?` 问号房间每个选项的含义，以及二/三幕 Boss 专属机制（`Sandpit` / `FranticEscape` / `CrabRage` 等）。 | 解决 7A 诊断出的协议词表盲区。 |
| **7D · 后期构筑 + 高进阶 & 全 5 角色** | 规划中 | 教宏观 AI 在一二幕积极锻造升级、删打击、拿 4 费 Boss 遗物和后期成长牌，并推广到进阶 A1–A10 与全 5 角色。 | 解决进二幕平均仅 0.5 张升级牌的构筑短板。 |

---

## Stage 1 导读：本阶段的训练数据与模型技术

在进入代码与公式之前，先回答两个最核心的问题：

### 1. 本阶段用的 Training Data 是什么？（不是离线数据集）
- **在线交互生成（On-Policy）**：强化学习没有预先录好的对局 CSV。训练第 0 步模型权重是随机初始化的，8 个并行进程一边在模拟器里打牌一边实时生成 `(state, candidates, action, reward)` 轨迹；每攒够 2,048 步更新一次网络后，**立刻丢弃旧轨迹**，用新策略去打下一批新战斗。
- **卡牌、遗物与血量从哪来？** 全部来自底层 Rust 模拟器 `sts2-core` 内置的游戏规则（`CombatConfig::new(Character::Ironclad, seed, 0)`）：默认填入铁甲战士**固定初始 10 张牌**（5× `StrikeIronclad`、4× `DefendIronclad`、1× `Bash`）、**固定遗物** `BurningBlood`（燃烧之血）、**固定满血 80 / 3 费**，以及敌人战斗中塞进牌堆的 `Slimed` / `Dazed` 状态牌。
- **每局什么在变？** Python 每次 `reset()` 随机抽取 `(seed, encounter)`，由引擎现场生成怪物血量、洗抽牌堆、抽起手 5 张牌并滚动怪物意图。
- **数据切分与诚实边界**：训练集覆盖 13 个第一幕普通怪池（`seed ∈ [10000, 1000000)`），另锁死互斥的 `dev` 200 局、盲测 `test` 500 局，以及 3 个训练外未见普通怪池 300 局。本阶段**只学“极有限卡组 × 普通怪池”下的出牌节奏**，尚不认识其他抓牌、遗物、药水与选牌弹窗（留给 Stage 2）。

### 2. 本阶段用了哪些模型与算法技术？
- **问题建模（Masked POMDP）**：抽牌堆只编码无序计数、故意不编码怪物名称 ID 以逼出泛化；动态合法动作采用 `MAX_ACTIONS = 64` + 严格布尔掩码（超限报错、禁止静默截断）；严格区分自然终局 `terminated` 与步数截断 `truncated`。
- **网络架构（`CandidateActorCritic`）**：约 5 万参数的轻量 MLP——局面编码器提取 128 维表征，价值头只读局面输出 $V(s)$，打分头共享权重逐一给候选打分并在 softmax 前以 `-1e9` 屏蔽填充位。
- **三步递进训练栈**：单遭遇手写 **REINFORCE** 做 5 项掩码/梯度数学体检 → 接 **SB3 `MaskablePPO`** 建立参照 → 从零手写 8 进程并行 **PyTorch PPO + GAE**（含截断自举、裁剪价值损失、线性熵退火与 KL 早停）。
- **奖励消融与严谨评测**：纯胜负稀疏奖励（`+1/-1`）对比掉血惩罚（`1 - 0.8·hp_loss/80`）；3 随机种子训练，按 `dev` 选模，500 局盲测做配对 Bootstrap 95% CI 检验并抽检逐回合实盘日志防作弊。
- **模型包导出**：导出含 `model.onnx` + `manifest.json` + `test_cases.json` + SHA-256 的标准化模型包，完成 120 个真实快照的 PyTorch vs ONNX Runtime 数值对齐。

---

## Stage 1 技术细节目录

- [0. 前提：现成模拟器长什么样，怎么准备环境](#0-前提现成模拟器长什么样怎么准备环境)
- [1. 把一场战斗建模成 MDP（并防住信息泄漏）](#1-把一场战斗建模成-mdp并防住信息泄漏)
- [2. 特征工程：把 JSON 快照编码成神经网络张量](#2-特征工程把-json-快照编码成神经网络张量)
- [3. 先别急着炼丹：建立评测协议、两条基线与确定性回放](#3-先别急着炼丹建立评测协议两条基线与确定性回放)
- [4. 神经网络设计：为什么用「候选打分」架构而不是固定输出头](#4-神经网络设计为什么用候选打分架构而不是固定输出头)
- [5. 最小闭环：手写 REINFORCE 与 5 项掩码/梯度体检](#5-最小闭环手写-reinforce-与-5-项掩码梯度体检)
- [6. 用现成库做参照：接入 `MaskablePPO`（以及我们踩到的线程坑）](#6-用现成库做参照接入-maskableppo以及我们踩到的线程坑)
- [7. 从零手写 PyTorch PPO + GAE](#7-从零手写-pytorch-ppo--gae)
- [8. 奖励消融与实盘体检：从「100% 胜率」到「少掉血」](#8-奖励消融与实盘体检从100-胜率到少掉血)
- [9. 导出 ONNX 模型包与跨运行时数值对齐](#9-导出-onnx-模型包与跨运行时数值对齐)
- [10. 目前做到了哪里，下一部分要做什么](#10-目前做到了哪里下一部分要做什么)

---

## 0. 前提：现成模拟器长什么样，怎么准备环境

### 0.1 我们手里的模拟器接口

假设你已经有了一个同步、确定性的战斗引擎封装 [`python/combat.py`](../python/combat.py)。它只有两个核心方法：

```python
from combat import Combat

with Combat() as env:
    state = env.reset(seed=2009, encounter="OVERGROWTH_CRAWLERS")
    next_state = env.step(0)  # 参数是当前 state["actions"] 的下标
```

每次 `reset` 或 `step` 返回一个 JSON 字典（我们叫它**快照 Snapshot**），结构大致如下：

```json
{
  "protocol_version": "combat-v1",
  "game_version": "sts2-0.111.0",
  "snapshot_id": 0,
  "encounter": "OVERGROWTH_CRAWLERS",
  "status": "play",
  "round": 1,
  "energy": 3,
  "max_energy": 3,
  "player": {"id": 0, "hp": 80, "max_hp": 80, "block": 0, "powers": []},
  "enemies": [
    {
      "id": 1, "kind": "Shrinker Beetle", "hp": 40, "max_hp": 40, "block": 0,
      "powers": [], "intents": [{"kind": "Debuff", "attack": null}]
    }
  ],
  "hand": [
    {"id": 10, "kind": "StrikeIronclad", "card_type": "Attack", "cost": 1, "upgraded": 0}
  ],
  "relics": ["BurningBlood"],
  "draw_count": 5, "discard_count": 0, "exhaust_count": 0,
  "draw_pile": ["Bash", "DefendIronclad", "DefendIronclad", "StrikeIronclad", "StrikeIronclad"],
  "discard_pile": [], "exhaust_pile": [],
  "actions": [
    {"type": "play", "slot": 0, "card_id": 10, "target": 1},
    {"type": "end"}
  ]
}
```

### 0.2 锁定第一版问题的范围

新手学 RL 最容易犯的错，是一上来就想训练「全角色、全卡池、整局通关」。问题空间太大时，训练不动你根本分不清是代码写错了、奖励设歪了，还是模型容量不够。

我们先把第一版问题收缩到一个**有真实策略深度、但几天内能彻底吃透**的子集：
- **角色 / 难度**：铁甲战士（Ironclad），进阶 0（Ascension 0），初始卡组（5 打击、4 防御、1 痛击）+ 燃烧之血。
- **场景**：第一幕 Overgrowth 的全部 **16 个普通怪物遭遇**（4 个弱怪池 + 12 个普通怪池）。
- **动作类型**：仅处理出牌（`play`）和结束回合（`end`），不含药水和选牌弹窗。

### 0.3 准备 Python 依赖

在项目根目录创建 Python 3.12 虚拟环境（PyTorch / ONNX Runtime / SB3 均有现成 arm64/x64 wheel）：

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy torch gymnasium sb3-contrib stable-baselines3 onnx onnxscript onnxruntime scipy
```

---

## 1. 把一场战斗建模成 MDP（并防住信息泄漏）

强化学习的标准数学框架是马尔可夫决策过程（MDP）：$(S, A, P, R, \gamma)$。但《杀戮尖塔 2》这类卡牌游戏有三个**非常关键的特殊点**，直接决定你能不能把模型迁移到真实游戏里。

### 1.1 部分可观测性（POMDP）：绝不把「上帝视角」喂给模型

模拟器内部知道抽牌堆的顺序、随机种子、敌人下一回合未揭示的意图。但**真实玩家（以及未来读内存的只读 Mod）看不到这些**。

如果训练时不小心把抽牌堆顺序或 `encounter` 名称喂给了模型，会出现两种灾难：
1. **实机崩溃**：训练时靠作弊信息拿高分，放到真机上没有这个字段，策略立刻失效。
2. **背题而非学策略**：如果把怪物名 one-hot 塞进输入，模型可能只记住「遇到名字 A 就狂点打击」，一旦遇到未训练过的新怪物就彻底抓瞎。

因此我们在契约 [`contracts/combat_protocol.json`](../contracts/combat_protocol.json) 和校验层 [`python/sts2_rl/protocol.py`](../python/sts2_rl/protocol.py) 中立下铁律：
- 抽牌堆/弃牌堆/消耗堆只允许以**排序后的多重集计数**输入（对应游戏里玩家点开牌堆能看到“还剩几张打击”，但看不到顺序）。
- **不编码怪物名字 ID、不编码遭遇 ID、不编码种子**，模型只能通过怪物的血量、格挡、当前意图、Buff/Debuff 来做判断。

### 1.2 动态动作空间与严格掩码（禁止静默截断）

在棋类或 Atari 里，动作空间是固定的（比如上下左右 4 个键）。但在 STS2 里，每一帧的合法动作都在变：
- 这回合手里有 3 张打击、面前 2 个怪，合法动作有 $3 \times 2 + 1 = 7$ 个；
- 能量花光后，合法动作只剩 1 个（结束回合）；
- 敌人被塞了状态牌或召唤小怪，合法动作数可能飙到 20+。

解决办法是**固定上限 + 布尔掩码**：
- 设定上限 `MAX_ACTIONS = 64`（实测 16 个普通遭遇 800 局中最大合法动作数为 21，64 留有充裕余量）。
- 每一步输出一个长度为 64 的 `action_mask`：`True` 表示该槽位是合法候选，`False` 表示空填充位。
- **工程红线**：在 [`validate_snapshot()`](../python/sts2_rl/protocol.py) 里强制检查——如果非终局出现了空候选、未知动作类型、或候选数超过 64，**立刻抛异常停止**，绝不静默截断（静默截断会让模型错过关键动作却毫无察觉）。

### 1.3 `terminated` vs `truncated`：RL 里最容易写错的一行代码

Gymnasium 把回合结束分成两种标志：
- **`terminated=True`**：真正的自然终局（赢了 `won` 或死了 `lost`）。此时未来不再有回报，目标价值就是即时奖励 $r_t$，**自举值为 0**。
- **`truncated=True`**：为了防止死循环人为设了最大步数上限（我们设为 `max_steps=200`）。战斗本身没结束，只是被时间掐断了。此时如果把未来价值当成 0，就会错误惩罚长局——正确做法是用价值网络对截断那一刻的状态估计 $V(s_T)$ 来**自举（bootstrap）**。

在 [`STS2CombatEnv.step()`](../python/sts2_rl/env.py) 和并行环境 [`VecCombatEnv`](../python/sts2_rl/env.py) 中，我们在自动 `reset()` 之前会专门把截断帧的真实 `terminal_obs` 存下来，留给后面的 GAE 计算使用。

---

## 2. 特征工程：把 JSON 快照编码成神经网络张量

神经网络只认定长浮点张量。我们的编码器 [`python/sts2_rl/encoder.py`](../python/sts2_rl/encoder.py) 把每一帧 JSON 严格转换成三个张量：

| 张量 | 形状 | 类型 | 含义 |
| --- | --- | --- | --- |
| `state_vec` | `(248,)` | `float32` | 全局局面特征 |
| `action_feats` | `(64, 49)` | `float32` | 每个候选动作各自的特征 |
| `action_mask` | `(64,)` | `bool` | 哪些候选槽位合法 |

### 2.1 局面向量 `state_vec`（248 维）

所有数值统一缩放到大致 $[-1, 2]$ 区间，防止梯度爆炸：
1. **全局标量（14 维）**：回合数 `/15`、玩家 HP `/80`、最大 HP `/80`、血量比、格挡 `/30`、当前/最大能量 `/5`、抽/弃/耗牌堆数量 `/15`、手牌数 `/10`、存活敌人数 `/5`、**本回合总入伤（含缠绕 `Constrict`）** `/30`、**未格挡净入伤** `/30`。
2. **玩家状态效果（15 维）**：按固定词表（`Strength`、`Dexterity`、`Vulnerable`、`Weak`、`Frail`、`Artifact`、`Constrict`、`Shrink`、`Slippery`、`Tangled`、`Minion`、`Illusion`、`Ritual`、`Thorns` + 槽位 0 给 `__UNKNOWN__`）存层数 `/10` 并裁剪到 `[-5, 5]`。
3. **遗物标志（2 维）**：`__UNKNOWN__`、`BurningBlood`。
4. **手牌 / 抽牌堆 / 弃牌堆牌种计数（3 × 9 = 27 维）**：统计每种牌张数，完全不暴露顺序。
5. **固定 5 个敌人槽位（5 × 38 = 190 维）**：按敌人 `id` 排序，每槽含存活标志、HP/最大 HP/血量比、格挡、单次攻击伤害/段数/总攻击伤害、意图多热编码（15 维）、敌人状态效果（15 维）。

> **为什么没有用“怪物名字 Embedding”？**
> 我们故意省略了怪物名称。结果在后面的实验中你会看到：模型在**从未训练过的 3 个新遭遇**上依然拿到了 **100.0% 胜率**！靠的就是纯粹从血量、意图和状态词表里学到的通用战斗理解。

### 2.2 候选动作特征 `action_feats`（64 × 49 维）

这是让小模型也能学得又快又好的核心设计。对第 $i$ 个候选动作，我们编码 49 维特征：
- **基础属性（8 维）**：是否结束回合、是否出牌、手牌槽位、费用、费用占当前能量比、是否升级、是否有目标、打出后剩余能量。
- **牌种 one-hot（9 维）+ 牌型 one-hot（6 维）**。
- **由可见状态推导的战斗语义（10 维）**：
  - `est_damage`：按玩家力量/虚弱/`Shrink` 与目标易伤/`Slippery` 估算出的伤害；
  - `est_hp_damage`：扣掉目标格挡后的净扣血；
  - `is_lethal`：**这一击能不能直接斩杀目标（0 或 1）**；
  - `est_block` 与 `useful_block`：按敏捷/脆弱估算的格挡，以及其中真正能挡住本回合入伤的「有效格挡」；
  - `applies_vulnerable`：能否挂上易伤（目标有人工制品 `Artifact` 时归零）；
  - 目标是否正在攻击、目标入伤、目标血量比与绝对血量。
- **目标状态摘要（16 维）**：目标格挡 + 目标 15 维状态效果。

**重要原则**：这 49 维特征里每一项都是纯算术运算，且词表、基础卡面数值和缩放系数全部写在 [`contracts/combat_protocol.json`](../contracts/combat_protocol.json) 里。将来写 C# 桌面端推理时，只要照这份 JSON 实现同样的编码函数，就能做到 Python 和 C# 比特级对齐。

---

## 3. 先别急着炼丹：建立评测协议、两条基线与确定性回放

很多人在写 RL 时，训练曲线画得很高兴，却根本不知道模型到底比“瞎出牌”或“简单规则”强多少，也不知道是不是过拟合了几个固定种子。我们把 **M1 评估基建**放在写第一个神经网络之前。

### 3.1 互斥种子切分（杜绝数据泄漏）

在 [`contracts/seeds.json`](../contracts/seeds.json) 中锁死 5 组完全互斥的种子：
- `train`：种子 `10000 .. 999999`，只在 13 个可见遭遇里采样；
- `sanity_small`：100 局（种子 `500..599`），固定单遭遇 `CUBEX_CONSTRUCT_NORMAL`，专供小实验验梯度；
- `dev`：200 局（种子 `1000..1199`），13 个可见遭遇均衡分布，**只用来挑超参和最佳 checkpoint**；
- `test`：500 局（种子 `2000..2499`），13 个可见遭遇，**最终盲测，训练与调参阶段绝不偷看**；
- `unseen_encounters`：300 局（种子 `3000..3299`），3 个训练期间从未出现过的遭遇，检验泛化能力。

### 3.2 两条基线策略（[`python/sts2_rl/baselines.py`](../python/sts2_rl/baselines.py)）

1. **`RandomLegalPolicy`**：在合法动作里均匀随机选一个。它给所有实验划出地板线。
2. **`HeuristicPolicy`（优先斩杀再按意图防御）**：写一个认真的规则策略，按优先级决策：
   - 能一击斩杀敌人？优先斩杀正在攻击的敌人；
   - 本回合还有未格挡的入伤，且手里有防御？出防御；
   - 手里有痛击且目标非易伤、非 `Slippery`、血量 ≥ 15？先打痛击；
   - 否则集火血最少的攻击敌人；
   - 没收益了就结束回合（不浪费能量打 `Slimed` 或空过防御）。

### 3.3 为什么要做配对检验（Paired Test）和失败回放？

比较策略 A 和策略 B 时，让它们打**完全相同的 500 组 `(seed, encounter)`**，再对每一局求差值 $d_i = \text{win}_A(i) - \text{win}_B(i)$ 做 10,000 次 Bootstrap 重采样算 95% 置信区间（见 [`compare_paired()`](../python/sts2_rl/eval.py)）。同一套随机发牌下，方差会比独立采样小得多。

当两套策略胜率都接近 100% 时，我们还额外统计**双方都获胜的局上的配对掉血差**（`paired_hp_loss_diff_on_joint_wins`），负数表示策略 A 少掉血。

运行 M1 基线与失败回放验收：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.run_m1
```

实测基线结果：

| 评测集 | 策略 | 胜率 | 胜局平均掉血 | 平均决策数 |
| --- | --- | ---: | ---: | ---: |
| `sanity_small` (100) | Random Legal | 22.0% | 55.77 | 20.9 |
| `sanity_small` (100) | Heuristic | 84.0% | 51.43 | 34.2 |
| `dev` (200) | Random Legal | 42.0% | 40.46 | 23.0 |
| `dev` (200) | Heuristic | 69.0% | 26.06 | 33.0 |
| `test` (500) | Random Legal | 48.0% | 41.83 | 22.9 |
| `test` (500) | Heuristic | **70.0%** | **25.33** | 32.8 |
| `unseen_encounters` (300) | Random Legal | 42.3% | 35.52 | 22.3 |
| `unseen_encounters` (300) | Heuristic | **62.7%** | **27.96** | 31.4 |

同时，评测会自动保存每组策略的失败局轨迹与逐帧 SHA-256 哈希，用下面命令即可 100% 逐步复现任何一场败局：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.replay experiments/m1_baselines/heuristic_lethal_defend_test.json --index 0 --verbose
```

---

## 4. 神经网络设计：为什么用「候选打分」架构而不是固定输出头

传统 RL 教程里，策略网络通常是 `MLP(obs) -> Linear(hidden, num_actions)`。在卡牌游戏里这有两个大问题：
1. 槽位 0 这回合可能是「打击 → 敌人 1」，下回合可能是「防御」，再下回合可能是「结束回合」。固定输出头强行让每个输出神经元去死记硬背所有槽位组合，参数浪费严重且泛化差。
2. 候选列表顺序一变，固定输出头就失效。

我们采用 **CandidateActorCritic（候选打分 Actor-Critic）**（完整实现见 [`python/sts2_rl/model.py`](../python/sts2_rl/model.py)）：

```text
state_vec (B, 248) ──► StateEncoder MLP ──► state_emb (B, 128)
                                                │
                        ┌───────────────────────┴────────────────────────┐
                        ▼                                                ▼
               ValueHead (只读局面)                        扩展到每个候选 (B, 64, 128)
                        │                                                │
                        ▼                                 concat(state_emb, action_emb)
                    V(s) (B,)                                            │
                                                                         ▼
action_feats (B, 64, 49) ──► ActionEncoder MLP ──► action_emb ──► Scorer MLP ──► raw_logits (B, 64)
                                                                                       │
action_mask  (B, 64) ──────────────────────────────────────────────► where(mask, logits, -1e9)
                                                                                       │
                                                                                       ▼
                                                                             masked_logits (B, 64)
```

核心前向代码非常清爽，只有十几行：

```python
def forward(self, state_vec, action_feats, action_mask):
    state_emb = self.state_encoder(state_vec)              # (B, 128)
    value = self.value_head(state_emb).squeeze(-1)         # (B,) 价值头只读局面

    act_emb = self.action_encoder(action_feats)            # (B, 64, 64)
    state_exp = state_emb.unsqueeze(1).expand(-1, action_feats.shape[1], -1)
    raw_logits = self.scorer(torch.cat([state_exp, act_emb], dim=-1)).squeeze(-1)

    mask_bool = action_mask.to(dtype=torch.bool)
    masked_logits = torch.where(
        mask_bool, raw_logits, torch.full_like(raw_logits, -1e9)
    )
    return masked_logits, value
```

四个关键细节：
1. **权重共享（置换等变性）**：所有 64 个候选共用同一个 `action_encoder` 和 `scorer`。无论「痛击 → 敌人 2」排在第 0 位还是第 7 位，打分完全一致。
2. **价值头只读局面**：状态的期望回报 $V(s)$ 是局面的属性，不应该依赖候选动作的排列或填充内容。
3. **正交初始化**：隐藏层用 `orthogonal_(gain=sqrt(2))`，打分头最后一层用很小的 `gain=0.01`，保证训练第 0 步所有合法动作概率几乎均匀，避免初期过早坍缩到某一张牌。
4. **掩码在 softmax 之前**：在 `float32` 里 `exp(-1e9) == 0.0` 精确成立，因此填充位概率严格为 0，且不会把任何梯度传回填充槽位。

---

## 5. 最小闭环：手写 REINFORCE 与 5 项掩码/梯度体检

不要第一天就写 400 行 PPO！PPO 里有 GAE、ratio 裁剪、minibatch 洗牌、价值损失、熵正则……任何一个地方写反符号，模型都可能“看似在动实则不学”。

正确做法是**先用最简单的策略梯度算法 REINFORCE 在单一固定场景（`CUBEX_CONSTRUCT_NORMAL`）上跑通闭环**，并在训练开始前跑一遍**自动化数学体检**（见 [`verify_mask_and_gradients()`](../python/sts2_rl/train_reinforce.py)）：

1. **非法位概率检查**：`probs[~mask].max() == 0.0`。
2. **填充位篡改不变性**：把 `action_feats` 里所有无效位全改成 `999.0`，检查合法位 logits 和 `value` 的最大差值必须精确为 `0.0`。
3. **填充位零梯度**：对合法动作算 `-log_prob(a)` 反向传播后，无效位 `action_feats.grad` 必须精确为 `0.0`。
4. **价值头隔离检查**：策略损失反向传播后，`value_head` 所有参数的梯度必须精确为 `0.0`。
5. **梯度方向检查**：对正回报 `+1` 做一步 SGD 后，所选动作的 `log_prob` 必须严格上升（实测 `-1.7916 -> -1.7455`）；对负回报 `-1` 做一步 SGD 后，必须严格下降（`-1.7455 -> -1.7905`）。

体检全部通过后，REINFORCE 的更新公式只有 5 行：

$$
G_t = \sum_{k=0}^{T-t} \gamma^k r_{t+k}, \qquad
\mathcal{L} = -\mathbb{E}\big[\log \pi_\theta(a_t \mid s_t)\cdot \widehat{A}_t\big] - c_{\text{ent}}\,\mathcal{H}(\pi_\theta)
$$

其中 $\widehat{A}_t = \text{normalize}(G_t - b)$，$b$ 是一个简单的滑动平均基线。

运行命令：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.train_reinforce --episodes 800 --seed 0
```

结果令人惊喜（仅 13,123 步、耗时约 10 秒）：
- `Random Legal`：22.0% 胜率，胜局掉血 55.77
- `Heuristic`：84.0% 胜率，胜局掉血 51.43（34.2 步）
- **手写 REINFORCE**：**100.0%（100/100）胜率，胜局掉血 20.12（13.5 步）！**

为什么最朴素的 REINFORCE 竟然反杀启发式？因为 `Cubex Construct` 拖得越久威胁越大，启发式习惯有伤害就防御，把战斗拖到 34 步反而掉了 51 血甚至暴毙；REINFORCE 直接学会了速杀，少掉 31 血还 100% 赢！这说明我们的**环境、特征、掩码和梯度链完全正确**。

---

## 6. 用现成库做参照：接入 `MaskablePPO`（以及我们踩到的线程坑）

接下来扩大到全部 13 个训练遭遇。在自己手写 PPO 之前，先用业界现成的 [`sb3_contrib.MaskablePPO`](../python/sts2_rl/train_sb3.py) 跑一个参照物——如果现成库能学出来，说明问题可解；如果我们手写的 PPO 还能比它更小、更快、更省血，说明我们的候选打分架构确实有效。

### 6.1 接入方式

SB3 的 `MaskablePPO` 要求环境提供一个 `action_masks()` 方法并返回扁平观测向量。我们给 `STS2CombatEnv` 加了 `obs_mode="flat"`（把 248 维状态和 `64×49` 候选特征拼成一个 3,384 维向量），套上 `ActionMasker` 即可直接训练：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.train_sb3 --timesteps 250000 --n-envs 4 --seed 0
```

### 6.2 我们踩到的真实工程坑：SB3 的 `predict` 不是线程安全的

第一次跑完训练进入 4 线程并行评测时，程序直接抛出：
```text
ValueError: illegal action 3 (valid count=1, seed=1000, encounter=FUZZY_WURM_CRAWLER_WEAK)
```
排查发现：`sb3_contrib.MaskablePPO` 内部把动作分布缓存为 `self.policy.action_dist` 上的可变属性。4 个线程同时调用同一个模型的 `.predict(..., action_masks=mask)` 时，线程 B 的掩码覆盖了线程 A 的掩码，导致输出非法动作！
- **修复**：在 `SB3MaskablePolicyAdapter.act` 中加一把 `threading.Lock()`。
- **延伸收获**：我们自己写的 `CandidateActorCritic.forward()` 是完全无状态的纯函数，天然线程安全，这在多线程评估和桌面端推理里非常省心。

### 6.3 参照成绩（25 万步，耗时 48 秒，5,207 SPS）

- `dev` (200)：**99.0%** 胜率（胜局掉血 26.62）
- `test` (500)：**99.8%** 胜率（胜局掉血 28.07，比启发式 70.0% 高 +29.8%）
- `unseen_encounters` (300)：**100.0%** 胜率（胜局掉血 27.12，比启发式 62.7% 高 +37.3%）

注意这个关键现象：**纯胜负奖励（赢 +1 / 输 -1）已经让胜率接近 100%，但胜局平均掉了 28 血！** 这为第 8 章的奖励消融埋下了完美的伏笔。

---

## 7. 从零手写 PyTorch PPO + GAE

现在我们把「候选打分网络」和「手写 PPO + GAE」结合起来（完整代码见 [`python/sts2_rl/train_ppo.py`](../python/sts2_rl/train_ppo.py)）。

### 7.1 为什么用 8 个并行 Rust 进程采样

单个 Rust 模拟器非常快，但如果 Python 每一步只推 1 个环境，PyTorch 每次前向 `batch=1` 的 Python 调度开销会成为瓶颈。我们写了一个轻量 [`VecCombatEnv`](../python/sts2_rl/env.py)，用线程池驱动 8 个常驻 `combat-bridge` 子进程，PyTorch 一次推理 `batch=8`。在 Apple M4 Max 上实测训练吞吐达到 **4,000–5,500 SPS**（40 万步只需约 80–100 秒）。

### 7.2 GAE（广义优势估计）的正确写法

每次收集 `num_steps=256` 步 × `num_envs=8` 环境 = 2,048 条转移后，从后往前算 GAE：

```python
for t in reversed(range(cfg.num_steps)):
    next_val_raw = next_value if t == cfg.num_steps - 1 else values_buf[t + 1]
    done = terminateds_buf[t] | truncateds_buf[t]
    next_nonterminal = (~done).astype(np.float32)

    # 关键区别：截断时用 V(terminal_obs) 自举；自然终局时自举值严格为 0
    bootstrap_val = np.where(
        truncateds_buf[t],
        trunc_bootstrap_buf[t],
        np.where(terminateds_buf[t], 0.0, next_val_raw),
    )
    delta = rewards_buf[t] + cfg.gamma * bootstrap_val - values_buf[t]
    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
    advantages[t] = last_gae

returns = advantages + values_buf
```

### 7.3 PPO 更新循环核心与监控指标

每个 rollout batch 切成 8 个 minibatch（每批 256 条），跑 4 个 epoch，每次更新计算三项损失：
1. **裁剪策略损失**：`max(-adv * ratio, -adv * clip(ratio, 1-0.2, 1+0.2))`（`adv` 在 minibatch 内标准化）。
2. **裁剪价值损失**：防止价值头单步跳变过大破坏共享的 `state_encoder` 表征。
3. **退火熵正则**：`ent_coef` 从 `0.015` 线性退火到 `0.003`，前期鼓励探索多出牌组合，后期收敛到稳定策略。
4. **KL 早停保护**：当近似 KL 散度超过 `1.5 * target_kl` 时提前结束当前 rollout 的多余 epoch。

训练时重点盯 4 个指标：
- `entropy`：应平滑下降但不应瞬间归零（归零说明策略塌缩）；
- `approx_kl`：健康区间一般在 `0.0005 ~ 0.02`；
- `explained_var`（价值解释方差 $1 - \text{Var}(y - \hat{y}) / \text{Var}(y)$）：越接近 1 说明价值头对胜负/掉血预测越准；
- `dev_win` / `dev_hp_loss`：每 25 次更新在 200 局 `dev` 上测一次，**只按 `dev` 保存 `best.pt`**，同时完整保存优化器状态、Python/NumPy/PyTorch RNG 状态、配置和 git commit hash。

运行纯胜负奖励（`sparse`）训练：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.train_ppo --reward-mode sparse --seed 0 --timesteps 400000
```

---

## 8. 奖励消融与实盘体检：从「100% 胜率」到「少掉血」

### 8.1 纯胜负奖励的瓶颈

观察 `sparse`（赢 `+1`、输 `-1`、中间 `0`）的训练日志，你会发现一个非常教科书的现象：
- 第 50 次更新（10 万步）时，`dev` 胜率就已经达到 **100.0%**，掉血 `21.30`。
- 之后到 40 万步，胜率一直锁在 100.0%，但掉血反而飘回 `23.6~24.5`，价值解释方差（EV）也停在 `0.5~0.7` 左右晃动。

原因很简单：**一旦策略几乎盘盘都能赢，每一局的回报就几乎恒等于 `+1.0`！** 赢下来剩 75 血和剩 5 血拿到的奖励一模一样，梯度里再也没有「省血」的信号了。

### 8.2 设计掉血惩罚（`hp_penalty`）

我们在终局获胜时加入线性掉血惩罚（战败仍为 `-1.0`，中间步仍为 `0.0`）：

$$
R_{\text{win}} = 1.0 - \alpha \cdot \frac{\text{hp\_loss}}{\text{max\_hp}}, \qquad \alpha = 0.8
$$

为什么选 $\alpha = 0.8$？
- **不会诱发「宁可死也不想掉血」的奖励黑客**：哪怕 1 血险胜（`hp_loss=79`），奖励也有 $+0.21$，仍然比战败 $-1.0$ 高出 $+1.21$；
- **不会诱发拖延**：因为折扣因子 $\gamma = 0.99 < 1$，早一回合赢拿到的正回报更大，所以模型只会在「确实能省血」时多打一张防御，绝不无意义拖回合。

运行 `hp_penalty` 消融实验（3 个随机种子 `0, 1, 2`）：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.train_ppo --reward-mode hp_penalty --hp-penalty-coef 0.8 --seed 1 --timesteps 400000
```

### 8.3 3 种子 500 局盲测与配对消融结果

汇总报告命令：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.report
```

完整结果见 [`experiments/m2_summary.md`](../experiments/m2_summary.md)，核心结论如下：

| 策略 | test 胜率 (500 局) | test 胜局掉血 | 平均步数 | vs Heuristic Δ胜率 (95% CI) | vs Heuristic 同胜局Δ掉血 (95% CI) | 未见遭遇胜率 (300 局) |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Random Legal | 48.0% | 41.83 | 22.9 | -22.0% [-26.2%, -17.6%] | +26.03 [+23.86, +28.19] | 42.3% |
| Heuristic (斩杀+防御) | 70.0% | 25.33 | 32.8 | 0.0% | 0.00 | 62.7% |
| SB3 MaskablePPO (参照) | 99.8% | 28.07 | 15.4 | +29.8% [+25.8%, +33.8%] | -2.31 [-3.84, -0.81] | 100.0% |
| PPO `sparse` (3 种子均值) | **100.0%** | 22.29 | 14.8 | +30.0% [+26.2%, +34.0%] | -5.95 ~ -6.74 | **100.0%** |
| PPO `hp_penalty` (3 种子均值) | **100.0%** | **19.43** | 15.4 | +30.0% [+26.2%, +34.0%] | **-8.35 ~ -9.81** | **100.0%** |

**同种子配对检验（`hp_penalty` 减 `sparse`，500 局盲测）**：
- seed 0：Δ胜率 `0.0%` | 同胜局 Δ掉血 **`-2.40 [-2.96, -1.84]`** | Δ步数 `+0.39`
- seed 1：Δ胜率 `0.0%` | 同胜局 Δ掉血 **`-2.76 [-3.27, -2.24]`** | Δ步数 `+0.55`
- seed 2：Δ胜率 `0.0%` | 同胜局 Δ掉血 **`-3.42 [-4.03, -2.82]`** | Δ步数 `+1.03`

同时，价值头的解释方差 `explained_var` 从 `sparse` 的 `~0.55` 跃升至 `hp_penalty` 的 **`~0.85`**——因为目标回报变成连续平滑的省血分数，Critic 真正学会了评估每一局“能剩多少血”。

### 8.4 遇到「100% 胜率」时一定要做：实盘逐回合体检

做 RL 时，**任何“好得不像真的”成绩都必须抽检真实对局日志**，防止模型钻了模拟器的空子。

我们抽检了最难的遭遇之一 `OVERGROWTH_CRAWLERS`（种子 `2009`，Random 0% 胜率，Heuristic 0% 胜率）：
- **Heuristic 的打法**：第 1 回合见怪要打人就先出防御，结果 `Shrinker Beetle` 活了 9 个回合一直给玩家挂 `Shrink`（减伤），玩家每次打击只剩 4 点伤害，最终第 9 回合 0/80 阵亡。
- **PPO `hp_penalty` 的打法**：
  - 第 1 回合：看穿只有 4 点入伤（战后燃烧之血能回 6 血），果断卖血打出 **3× 打击**全砸在 `Shrinker Beetle` 上（40 → 22 HP）；
  - 第 2 回合：`痛击 + 打击` 把 `Shrinker Beetle` 压到 11 HP；
  - 第 3 回合：2× 打击**直接击杀 `Shrinker Beetle`**，剩下 1 费顺手打防御挡伤；
  - 第 4–6 回合：给 `Fuzzy Wurm Crawler` 挂痛击易伤，吃满 3× 易伤打击（每张 9 伤），第 6 回合斩杀并触发燃烧之血回血，最终 **58/80 HP** 干脆利落收尾！

每一张牌、费用、格挡、易伤倍率、回血全部合法。AI 是真的学出了高阶爬塔直觉——**什么时候该卖血抢节奏秒杀威胁源，什么时候该补防**。

---

## 9. 导出 ONNX 模型包与跨运行时数值对齐

训练好 `.pt` 权重只是科研终点，离玩家端桌面助手还差最后一步：脱离 Python 与 PyTorch 依赖，导出为标准 **ONNX 模型包**（见 [`python/sts2_rl/export_onnx.py`](../python/sts2_rl/export_onnx.py)）。

运行导出（选用在 `dev` 上表现最好的 `ppo_hp_penalty_seed1`）：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.export_onnx experiments/m2_ppo_hp_penalty/seed_1/best.pt --out-dir experiments/model_package
```

生成的 [`experiments/model_package/`](../experiments/model_package/manifest.json) 包含三个文件：
1. `model.onnx`：输入 `(state_vec, action_feats, action_mask)`，输出 `(logits, probs, value)`；
2. `manifest.json`：记录协议版本、游戏版本、支持遭遇、张量维度、完整词表、归一化参数、`model.onnx` 的 SHA-256 校验值；
3. `test_cases.json`：25 个真实战斗快照及其预期 Top-3 动作排序和价值输出，供未来 C# 桌面端做单元测试对齐。

导出脚本自动在 **120 个真实快照**上做 PyTorch vs ONNX Runtime 数值核验：
- 最大有效 logit 绝对误差：`3.81e-6`
- 最大概率绝对误差：`5.07e-7`
- 最大价值绝对误差：`7.15e-7`
- Top-1 / Top-3 排序一致率：**100.0%（120/120）**
- 单次 CPU 推理延迟：P50 **0.046 ms**，P95 **0.072 ms**（远低于实机助手 150 ms 预算）。

最后，可以用 [`demo_advisor.py`](../python/sts2_rl/demo_advisor.py) 直接体验 ONNX Runtime 给出的 Top-3 建议输出（注意标注为策略偏好 `preference`，绝不误导玩家标成「胜率」）：

```sh
PYTHONPATH=python .venv/bin/python -m sts2_rl.demo_advisor --encounter OVERGROWTH_CRAWLERS --seed 2009 --print-steps 5
```

输出示例：

```text
[snap #4 | R2 | HP 76/80 Blk 0 E 3] Shrinker Beetle#1(HP 22, blk 0), Fuzzy Wurm Crawler#2(HP 55, blk 0)
  #1 (preference  99.0%): Play [3] Bash (cost 2) -> Shrinker Beetle#1 (HP 22/40)
  #2 (preference   0.7%): Play [0] StrikeIronclad (cost 1) -> Shrinker Beetle#1 (HP 22/40)
  #3 (preference   0.3%): Play [2] StrikeIronclad (cost 1) -> Shrinker Beetle#1 (HP 22/40)
```

---

# Stage 2：复杂战斗（全卡池 / 遗物 / 药水 / 选牌弹窗 / 精英与 Boss）

## Stage 2 导读：本阶段的训练数据与模型技术

### 1. 本阶段用的 Training Data 是什么？
- **依然是 On-Policy 在线交互**，但每局开场由 [`sample_act1_loadout()`](../python/sts2_rl/stage2/protocol.py) 按真实第一幕爬塔进度现场合成卡组、遗物、药水与残血开局：
  - **全量目录**（直接从 `sts2-core` 导出，见 [`contracts/stage2_protocol.json`](../contracts/stage2_protocol.json)）：**85 张铁甲战士单人卡牌**（含升级 + 16 种状态/诅咒牌）、**126 件遗物**、**48 种药水**。
  - **分房间成长分布**：普通怪（加 1–7 牌、15% 升级、0–2 额外遗物、0–2 药水、40–80 HP）；精英怪（加 4–9 牌、25% 升级、1–3 遗物、1–2 药水、45–80 HP）；第一幕 Boss（删 0–2 打击、加 6–12 牌、35% 升级、2–4 遗物、1–3 药水、50–80 HP）。
- **遭遇切分**（见 [`contracts/stage2_seeds.json`](../contracts/stage2_seeds.json)）：覆盖 Overgrowth 全部 **22 个遭遇**。训练集用 **17 个遭遇**（13 普通 + 2 精英 `BYGONE_EFFIGY`/`PHROG_PARASITE` + 2 Boss `CEREMONIAL_BEAST`/`THE_KIN`，按 45%/30%/25% 抽样）；另锁死互斥 `dev` 240 局（普通/精英/Boss 各 80）、`test` 500 局（200 普通 + 150 精英 + 150 Boss），以及 300 局 `unseen_encounters`（含**完全未见精英 `BYRDONIS_ELITE`** 与**完全未见 Boss `VANTOM_BOSS`**）。

### 2. 本阶段用了哪些模型与算法技术？
- **引擎实时数值预览（`CombatState::card_preview`）**：不再手写卡面表，直接从 Rust 引擎拿到每张牌瞄准目标后的实时伤害/格挡/抽牌/回费/自残/易伤数值（自动覆盖全身撞击、完美打击、纸蛙易伤、力量/虚弱/脆弱等）。
- **统一 5 类候选动作**：`play` / `potion` / `end` / `choose_pick` / `choose_done` 全部塞进同一个 64 槽掩码候选列表，多选弹窗拆成单步逐张挑选。
- **架构升级——[`SetCandidateActorCritic`](../python/sts2_rl/stage2/model.py)（344K 参数）**：
  - 共享离散 Embeddings：Card (103×24)、Relic (128×16)、Potion (50×16)；
  - DeepSets 变长集合池化（`masked mean + max`）：手牌、遗物、药水严格置换不变；抽/弃/耗三堆用可微分 Bag-of-Embeddings（无抽牌顺序泄漏）；
  - 敌人 2-Head Masked Self-Attention（让 Boss 与小弟交互上下文）；
  - 跨候选上下文池化（Cross-Candidate Context）+ `-1e9` 严格掩码。
- **60 万步 PPO + GAE（`γ = 0.995`）+ 13 路输入 ONNX 导出验证**。

---

## S2.1 引擎升级与新架构不变性体检

- [src/main.rs](../src/main.rs) 新增 `list_catalog`、任意卡牌/升级/遗物/药水开局、实时 `card_preview`、`UsePotion` 与 `Status::Decision`（`ChooseCards`），400 局全卡池压测（7,602 步，含 211 步选牌与 416 次喝药）**0 报错 / 0 截断 / 0 unsupported**，且 Stage 1 的 `python/check.py` 保持 100% 兼容。
- [`stage2/run_baselines.py`](../python/sts2_rl/stage2/run_baselines.py) 跑完 6 项体检：非法位概率 `0.0`、填充位篡改泄漏 `0.0`、**反转手牌与遗物顺序后 value 差值 `0.0`**（证明 DeepSets 严格置换不变）、非法位梯度 `0.0`、策略损失对价值头梯度 `0.0`。

---

## S2.2 训练全过程拆解：Loss 函数、一次 Update 内部细节与排错

本节完整记录 [`python/sts2_rl/stage2/train_ppo.py`](../python/sts2_rl/stage2/train_ppo.py) 是如何把 344K 参数的 `SetCandidateActorCritic` 训出来的。

### 1. 总 Loss 公式逐项拆解

$$
\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{clip}}(\theta) + c_v \cdot \mathcal{L}_{\text{VF}}(\theta) - c_{\text{ent}}(t) \cdot \mathcal{H}(\pi_\theta)
$$

```python
logratio = new_lp - b_logprobs[mb]
ratio = logratio.exp()

# 1) 策略裁剪损失：因为最小化负目标，取 max 作为保守下界
mb_adv = (b_advantages[mb] - b_advantages[mb].mean()) / (b_advantages[mb].std() + 1e-8)
pg_loss = torch.max(
    -mb_adv * ratio,
    -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
).mean()

# 2) 裁剪价值损失（c_v = 0.5）：限制 Critic 单步变化，保护共享 Embedding
v_clipped = b_values[mb] + torch.clamp(new_val - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
v_loss = 0.5 * torch.max((new_val - b_returns[mb]) ** 2, (v_clipped - b_returns[mb]) ** 2).mean()

# 3) 线性退火熵正则（c_ent: 0.020 -> 0.004）
ent_loss = entropy.mean()
loss = pg_loss - ent_coef_now * ent_loss + cfg.vf_coef * v_loss
```

- **为什么策略损失用 `torch.max`？** 当好动作（`adv > 0`）概率已被拉高超旧策略 1.2 倍、或坏动作（`adv < 0`）跌破 0.8 倍时，裁剪项比未裁剪项更大，梯度被截断为 0，防止一次更新把策略拉崩。
- **为什么要裁剪价值损失？** Actor 与 Critic 共享底层的 Card/Relic/Potion Embeddings 和 StateFusion MLP，裁剪价值头步长可防止 Boss 暴毙的大误差把共享表征冲散。
- **为什么熵系数要线性退火？** Stage 2 有 85 张牌和 48 种药水，前期用较高熵（`0.020`）逼出冷门连招探索，后期降到 `0.004` 收敛到果断斩杀。

### 2. 一次 Update（2,048 步）的 4 个内部阶段

60 万步共执行 **292 次 Update**，每次 Update 严格走完 4 步：
1. **Rollout 采样（`eval` + `no_grad`）**：8 个 Rust 进程并行跑 256 步 = 2,048 条转移，按策略分布**随机采样**动作（非 argmax），记录 13 路张量、旧 `log_prob`、`value`、`reward`、`terminated`/`truncated`；遇截断帧立刻算 `V(terminal_obs)`。
2. **倒序算 GAE（`γ = 0.995, λ = 0.95`）**：Boss 战长达 35–45 步，`0.995^40 = 0.82`（相比 `0.99^40 = 0.67`），让前期开能力牌/喝药水能更清晰地分到终局斩杀的功劳。
3. **4 Epochs × 8 Minibatches 梯度更新**：2,048 条数据打乱切 8 块（每块 256），共 32 次 Adam 步进（`lr: 3e-4 → 2e-5` 线性退火，`eps=1e-5`，全局梯度裁剪 `0.5`）。每轮结束检查 `approx_kl = mean((ratio - 1) - logratio)`，超 `0.045` 早停本轮。
4. **每 25 次 Update 跑一次 240 局 `dev` 盲考**：切到 greedy argmax 评估，仅当刷新 `dev_score = dev_win - 0.0005 * win_hp_loss` 时覆写 `best.pt`（完整保存优化器、RNG、配置和 commit）。

### 3. 实际训练命令与日志解读

```sh
# 1) 契约生成 + 模型不变性体检 + 基线评测
PYTHONPATH=python .venv/bin/python -m sts2_rl.stage2.run_baselines

# 2) 先跑单种子确认曲线与吞吐健康，再并行补跑其余种子及 sparse 消融
PYTHONPATH=python .venv/bin/python -m sts2_rl.stage2.train_ppo --reward-mode hp_penalty --hp-penalty-coef 0.35 --seed 0 --timesteps 600000
PYTHONPATH=python .venv/bin/python -m sts2_rl.stage2.train_ppo --reward-mode hp_penalty --hp-penalty-coef 0.35 --seed 1 --timesteps 600000
PYTHONPATH=python .venv/bin/python -m sts2_rl.stage2.train_ppo --reward-mode hp_penalty --hp-penalty-coef 0.35 --seed 2 --timesteps 600000
PYTHONPATH=python .venv/bin/python -m sts2_rl.stage2.train_ppo --reward-mode sparse --seed 0 --timesteps 600000
```

一行真实训练日志的读法：
```text
[S2 hp_penalty s=2] upd=250/292 step= 512000 sps= 953 | dev= 91.7% (M=100.0% E=91.2% B=83.8%) hp=19.9 pots=1.43 | ent=0.660 kl=0.0011 ev=0.704 *BEST*
```
- `M / E / B`：分房间看普通/精英/Boss 胜率，能立刻定位短板；
- `pots=1.43`：确认模型真的在用事件/精英/Boss 药水（而不是忽略药水动作）；
- `ent=0.660`（初期 `~0.96` → 后期 `~0.60`）：若过早掉破 `0.1` 说明策略坍缩；
- `kl=0.0011`（健康区间 `0.0005–0.02`）：若频繁超 `0.05` 需调低 `lr`；
- `ev=0.704`（后期 `0.66–0.82`）：若长期 `≤ 0` 优先查 `terminated/truncated` 自举或异常特征尺度。

---

## S2.3 500 局盲测、未见精英/Boss 泛化与实盘连招抽检

完整报告见 [`experiments/stage2_summary.md`](../experiments/stage2_summary.md)：

| 策略 | test 总胜率 (500) | 普通 (200) | 精英 (150) | Boss (150) | 胜局掉血 | vs Heuristic Δ胜率 (95% CI) | 未见总胜率 (300) | 未见精英 (`BYRDONIS`) | 未见 Boss (`VANTOM`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Stage2 Random | 25.4% | 53.5% | 8.7% | 4.7% | 27.76 | -43.8% [-48.2%, -39.4%] | 40.3% | 21.7% | 1.7% |
| Stage2 Heuristic | 69.2% | 89.5% | 68.7% | 42.7% | 20.53 | 0.0% | 82.3% | 70.0% | 56.7% |
| Stage2 PPO `hp_penalty` (s=0) | 84.8% | 99.5% | 86.7% | 63.3% | 18.96 | +15.6% [+12.2%, +19.2%] | 89.3% | 93.3% | 53.3% |
| Stage2 PPO `hp_penalty` (s=1) | 89.8% | 98.5% | 92.0% | 76.0% | 19.76 | +20.6% [+16.8%, +24.4%] | 91.3% | 95.0% | 61.7% |
| Stage2 PPO `hp_penalty` (s=2) | **90.4%** | 99.0% | **92.7%** | **76.7%** | 20.44 | **+21.2% [+17.6%, +25.0%]** | 93.3% | **98.3%** | 68.3% |
| Stage2 PPO `sparse` (s=0, dev 最高) | 88.2% | 99.0% | 91.3% | 70.7% | 20.77 | +19.0% [+15.4%, +22.8%] | **93.7%** | 93.3% | **75.0%** |

**真实 Boss 战连招抽检（`THE_KIN_BOSS` seed `20365`，62/80 残血开局）**：
- **Stage2 Heuristic**：第 1 回合在弃牌堆为空时浪费 `LiquidMemories`、不会用 `PrimalForce+`，拖到第 9 回合 0/80 战败；
- **Stage2 PPO**：第 1 回合打出 0 费 `PrimalForce+` 将 3 张打击变成 24 伤 `GiantRock+` 直接秒杀小弟 → 扔 `FirePotion` → 0 费时开 `LiquidMemories` 在选牌弹窗精准捞回 `GiantRock+` 免费打出第 4 记巨石 → 第 5 回合 `Armaments` 精准选牌升级 `StoneArmor` → 第 6 回合吃满 `PaperPhrog` 易伤 42 伤收尾，仅净掉 10 血（52/80）拿下 Boss！

---

## S2.4 Stage 2 ONNX 模型包与后续阶段

按 `dev` 选出的最佳模型（`stage2_ppo_sparse_s0`，`dev=92.9%`）已导出至 [`experiments/stage2_model_package/`](../experiments/stage2_model_package/manifest.json)：
- **120 个真实 Stage 2 快照 PyTorch vs ONNX Runtime 对齐**：最大概率误差 `4.77e-7`，最大价值误差 `8.94e-7`，Top-1 / Top-3 排序一致率 **100.0%**；
- **CPU 推理延迟**：P50 **0.153 ms**，P95 **0.214 ms**（比实机 150 ms 目标快 700 倍）。

---

# RL 工程实战手册：调参、排错、数据切分与在线推理优化

> 这一部分专门写给**熟悉游戏但对 RL 工程还不熟**的读者，回答从零训练到上线最常碰到的 4 个问题。

## 1. 一开始那些超参数是怎么设定的？

| 超参数 | 初始设定 | 为什么这样定？ | 什么信号说明要调它？ |
| --- | --- | --- | --- |
| `batch_size` (`num_envs × num_steps`) | `8 × 256 = 2,048` (`minibatch = 256`) | 单场战斗 15–35 步，2,048 步约覆盖 60–120 场完整对局，兼顾梯度方差与 On-Policy 数据新鲜度。 | 回报震荡剧烈 → 加大到 4,096；太慢 → 保持 2,048。 |
| `lr` & 优化器 | Adam `3e-4 → 2e-5`, `eps = 1e-5` | `3e-4` 是 PPO 经典黄金起点；线性退火防止后期震荡。 | `approx_kl > 0.04` 频繁出现 → 减半 `lr`。 |
| `gamma` | Stage 1: `0.99`；Stage 2: `0.995` | 40 步 Boss 战中 `0.99^40 = 0.67`，调到 `0.995^40 = 0.82`，第 1 回合开能力牌/药水更容易分到功劳。 | 短局 `0.99`，Boss/整局 `0.995–0.999`。 |
| `gae_lambda` / `clip_coef` / `vf_coef` | `0.95` / `0.2` / `0.5` | PPO 经典默认组合，平衡偏差/方差并保护共享表征。 | `clipfrac > 30%` → 降 `lr`。 |
| `ent_coef` | S1: `0.015 → 0.003`；S2: `0.020 → 0.004` | 卡池扩大到 85 张时前期需要更强探索，后期退火收敛到果断斩杀。 | 熵瞬间掉破 `0.1` → 调大初值。 |
| `hp_penalty_coef` ($\alpha$) | S1: `0.80`；S2: `0.35` | 保证「1 血险胜」远好于「战败 -1」。Boss 战胜率未饱和时必须调低 $\alpha$，避免为了省血牺牲胜率。 | 掉血降了但胜率跌了 → 调小 $\alpha$。 |

**最小调参优先级**：① 掩码与梯度 0 泄漏体检 → ② 奖励量级在 `[-1, +1]` 且无漏洞 → ③ `terminated/truncated` 自举无误 → ④ `lr` / `ent_coef` → ⑤ 网络结构。

## 2. Loss 与训练出问题了怎么办？（真实踩坑 + 故障速查）

强化学习里 **`pg_loss` 绝对值没有意义**，真正看的是 `dev` 胜率、`explained_var`、`approx_kl`、`entropy`。

**本项目真实踩过的 3 个坑**：
1. **Stage 1 胜率到 100% 后 `ev` 骤降、掉血漂移**：回报几乎恒等于 `+1.0`，方差归零导致 Critic 无信号；引入 `hp_penalty` 后 `ev` 稳在 `0.85+`。
2. **SB3 `MaskablePPO` 4 线程评测报 `illegal action`**：内部可变 `action_dist` 非线程安全，加 `threading.Lock()` 修复，也验证了自研无状态模型的并发优势。
3. **验证 90%+ 高胜率不是卡模拟器 bug**：训练前跑 400 局随机压测 + 6 项掩码/置换不变性体检（全 `0.0`），训练后逐行人工抽检 Boss 战实盘日志。

| 异常现象 | 最可能原因 | 第一步怎么查/修？ |
| --- | --- | --- |
| 胜率卡在随机基线不动 | 掩码/奖励符号写反、GAE 错位、优势未标准化 | 回单遭遇跑 `train_reinforce.py` 的 5 项数学体检（10 秒出结果）。 |
| `approx_kl > 0.05`，胜率暴跌 | `lr` 过高、或有未归一化的极大异常特征 | 检查特征裁剪 `[-5, 5]`、减半 `lr`、开 `target_kl=0.03` 早停。 |
| `entropy < 0.1` 过早坍缩 | `ent_coef` 太小或策略头初始化方差过大 | 最后一层用 `orthogonal_(gain=0.01)`，调大 `ent_coef`。 |
| `v_loss` 炸裂或 `ev ≤ 0` | `terminated`/`truncated` 混用、价值未裁剪 | 确认自然终局自举 `0`、截断帧取 `reset()` 前真实状态。 |
| `dev` 涨但 `test`/`unseen` 跌 | 训练种子太少，或泄露了怪物名/遭遇 ID | 扩大训练种子池并彻底去掉怪物名/遭遇 ID 特征。 |
| 截断率上升或主动找死 | Reward Hacking（如每步给正分或掉血惩罚重过战败） | 中间奖励置 `0`，确保 1 血险胜远高于战败 `-1.0`。 |

## 3. RL 没有离线数据集，为什么还要切分 Train / Dev / Test / Unseen？

- **`train`**：Stage 1 用 13 普通怪（`seed 10k..1M`）；Stage 2 用 17 遭遇（13 普通 + 2 精英 + 2 Boss，`seed 100k..1M`），并刻意按 **45% 普通 / 30% 精英 / 25% Boss** 过采样难题。
- **`dev`（200 / 240 局）**：训练中周期评估，**专门用来挑超参和选 `best.pt`**。
- **`test`（500 局）**：全程封存，绝不拿来调参；Stage 2 固化了每一局的卡组、遗物、药水与残血，保证所有策略打同一套考卷做配对检验。
- **`unseen_encounters`（300 局）**：包含训练外未见普通怪、未见精英 `BYRDONIS_ELITE` 和未见 Boss `VANTOM_BOSS`，专门检验是否背题。

## 4. Online Inference：线上推理怎么跑，做了哪些优化？

端到端链路：`快照到达 (snapshot_id) → 协议/超限校验 → 纯算术编码 → ONNX Runtime CPU → 屏蔽非法位 + Softmax 排序 → Top-3 策略偏好（不标胜率）`。

5 项实测优化：
1. **脱离 PyTorch/GPU**：导出纯 `model.onnx`（Stage 1 296 KB / Stage 2 1.4 MB）。
2. **锁定单线程（`intra_op=1, inter_op=1`）**：消除小模型的多线程唤醒开销，CPU 延迟压到 Stage 1 **P95 `0.072 ms`**、Stage 2 **P95 `0.214 ms`**（快于 150 ms 目标 700 倍）。
3. **10 次启动预热（Warmup）**：把首次算子优化与内存分配消化在开局前，消除首帧毛刺。
4. **`snapshot_id` 防错帧与安全降级**：玩家出牌或切换战斗立即清空旧建议；候选超限或未知版本立刻停建议，禁止静默截断。
5. **120 快照跨运行时门禁**：PyTorch vs ONNX Runtime 最大概率误差 `4.77e-7`，Top-1/Top-3 一致率 100%，并打包 `test_cases.json` 供 C# 端对齐。

---

# Stage 3 · 实机落地：C# 只读 Mod + Avalonia 跨平台 ONNX 桌面助手

## Stage 3 导读：本阶段的实机数据流与工程技术栈

Stage 3 不再重新训练权重，而是把训练阶段冻结的 `combat-v1` 决策协议与 `experiments/stage2_model_package/model.onnx` 严格移植到跨平台 .NET/C# 桌面端与只读 Mod，确保在真实游戏客户端旁给出亚毫秒级、可信赖的 Top-3 建议。

### 1. 实机数据流是什么？（零自动出牌、零隐信息泄漏）
- **只读 Mod 采集（[`mod/STS2ReadOnlyExporter/`](../mod/STS2ReadOnlyExporter/)）**：通过 `ICombatReflectionAdapter` 仅在游戏稳定决策点读取可见局面，经 `CombatSnapshotBuilder` 强制按字母序重排 `draw_pile` / `discard_pile` / `exhaust_pile` 杜绝抽牌顺序泄漏，绝不调用任何出牌、喝药、结束回合或 RNG 写入方法。
- **非阻塞回环管道（`Loopback NDJSON`, `127.0.0.1:47221`）**：`LoopbackPublisher` 使用有界 Channel 异步发送快照，永不卡死游戏渲染线程；玩家操作、切战斗、终局或断连时立即发送 `{"event":"clear"}` 清空过期建议。
- **失败安全停用（`GameVersionGuard` + `Stage2Protocol.Validate`）**：版本不符（`!= sts2-0.111.0`）、多人联机、非铁甲战士、候选数 `> 64` 或未知动作类型立即暂停建议，**严禁静默截断**。

### 2. 模型推理与跨平台技术栈
- **C# 逐位镜像编码器（[`desktop/STS2Companion.Core/Encoding/Stage2Encoder.cs`](../desktop/STS2Companion.Core/Encoding/Stage2Encoder.cs)）**：1:1 复刻 Python `stage2/encoder.py` 的全部 13 张输入张量；沿用 IEEE-754 `double` 中间运算后落 `float32` 存储，并用自定义 `PowerEntryConverter` 解析异构 `[["Strength", 2]]` 元组。
- **ONNX Runtime CPU 推理（[`desktop/STS2Companion.Core/Inference/OnnxAdvisor.cs`](../desktop/STS2Companion.Core/Inference/OnnxAdvisor.cs)）**：加载前校验 `model.onnx` SHA-256，使用 `Microsoft.ML.OnnxRuntime 1.32.0` 单线程（`IntraOp=1 / InterOp=1`）+ 10 次预热，稳定排序输出 Top-3（偏好差 `< 0.1%` 标记 `Near-Tie`）。
- **Avalonia 12 置顶小窗（[`desktop/STS2Companion.App/`](../desktop/STS2Companion.App/)）**：`Topmost=true` 紧凑悬浮窗，显式标注 **Policy Preference（策略偏好，非胜率）**，支持一键打包 `osx-arm64`（157 MB）与 `win-x64`（255 MB）独立目录（[`desktop/publish.sh`](../desktop/publish.sh)）。

### 3. 实战排错记录：macOS ORT 退出竞态（exit 134）
- 初版引用 `Microsoft.ML.OnnxRuntime 1.21.0` 时，120 个快照全部通过，但在 macOS arm64 进程退出时抛出底层 C++ `std::__1::system_error: mutex lock failed`。将 C# 包同步升至与 Python 一致的 **`1.32.0`** 并使用 `using var opts = new SessionOptions()` 显式释放后，退出码稳定为 `0`，且 ORT CPU P95 进一步从 `0.213 ms` 降到 `0.142 ms`。

### 4. 120 快照 Python ↔ C# 对齐、延迟与实盘回环联调结果
- 完整报告见 [`experiments/stage3_parity/summary.md`](../experiments/stage3_parity/summary.md) 与 [`experiments/stage3_parity/parity_report.json`](../experiments/stage3_parity/parity_report.json)：
  - **13 张编码张量误差**：最大 float32 绝对误差 **`2.980e-8`**（1 ULP），Int64 ID 错位 `0`，Bool Mask 错位 `0`。
  - **C# ORT vs Python ORT 推理对齐**：最大概率误差 `1.192e-7`，最大价值误差 `2.980e-7`，**Top-1 / Top-3 一致率 120/120（100.00%）**（含 5 个单独审计的 Near-Tie 快照）。
  - **预热端到端延迟（360 次：JSON 解析 + C# 编码 + ORT CPU）**：**P50 `0.197 ms` / P95 `0.226 ms` / P99 `0.237 ms` / Max `0.440 ms`**（远低于 150 ms 目标，快 **660×**；其中 C# 编码仅 `0.004 ms` P50）。
  - **安全门禁自检**：版本漂移、候选超限（65 > 64）、未知动作类型 3/3 全部拦截拒绝。
  - **实盘回环 E2E 联调**：用 `python -m sts2_rl.stage3_bridge_test stream-demo --seed 20365 --test-reconnect` 对接 `SnapshotPipeServer` 跑完 33 步 `THE_KIN_BOSS` Boss 战，中途强行断连重连，验证了出牌清空、断连清空、自动恢复与胜局终局清空全链路通过。
- Windows x64 / macOS arm64 安装、实机核验、断连重连与卸载清单见 [`mod/README.md`](../mod/README.md)。

---

## 游戏机制与 RL 术语速查（网页版支持正文中鼠标 Hover 弹出）

- **游戏机制**：`Shrink`（攻击减伤约 30%）、`Slippery`（首次受击伤害封顶 1，宜先用低费牌破盾）、`Constrict`（回合末受等于层数的伤害，可格挡）、`Artifact`（抵消下一次负面状态）、`Vulnerable`（受攻伤 +50%，配 `PaperPhrog` +75%）、`Tangled`（攻击牌费 +1）、`Status::Decision`（武装/消耗/液态记忆等选牌弹窗）、`card_preview`（引擎实时动态卡面预览）。
- **关键卡牌/遗物/药水**：`BurningBlood`（战后回 6 血）、`PaperPhrog`（易伤增伤至 75%）、`HornCleat`（第 2 回合给 14 格挡）、`PrimalForce+`（0 费把手里打击全变 24 伤 `GiantRock+`）、`LiquidMemories`（从弃牌堆捞 1 张牌变 0 费）、`FirePotion`（单体 20 伤）、`Armaments`（格挡并升级手牌）、`StoneArmor`（每回合加护甲）。
- **RL 与实机部署术语**：`On-Policy`（边打边学、更新完即弃旧轨迹）、`POMDP`（部分可观测决策）、`Action Mask`（softmax 前非法位置 `-1e9`）、`GAE`（广义优势估计）、`terminated`/`truncated`（自然终局自举 0 vs 步数截断自举 $V(s_T)$）、`approx_kl`（策略单步漂移量）、`explained_var`（价值头拟合精度）、`DeepSets`（置换不变变长集合池化）、`Avalonia`（跨平台 .NET 置顶窗）、`Loopback NDJSON`（127.0.0.1 逐行 JSON 管道）、`snapshot_id`（单调递增防错帧编号）、`Near-Tie`（前二策略偏好差 `< 0.1%` 提示）。

---

# Stage 4 · 第一幕整局闭环与跨战斗桥接（Ironclad A0 · Act 1 Overgrowth）

## Stage 4 导读：数据流与核心发现
- **真实整局引擎接入（[`src/main.rs`](../src/main.rs) + [`python/combat.py`](../python/combat.py)）**：接通 `sts2-core::run::Run` 完整 17 层第一幕流程（Neow / 完整可见地图 + 4 层前瞻特征 / 战斗 / 奖励 / 选牌 / 营火 / 宝箱 / 商店 / 事件），战斗房 100% 复用 `combat-v1` 快照，战斗外通过 `Run::accepts()` 预检实现 0 崩溃、0 截断。
- **固定盲测考卷与当前规则宏观（[`contracts/stage4_seeds.json`](../contracts/stage4_seeds.json) + [`macro_heuristic.py`](../python/sts2_rl/stage4/macro_heuristic.py)）**：锁定 `dev=60` 局 + `test=140` 局，所有对照臂共享同一套确定性手工规则宏观（Stage 4 暂未引入宏观 RL，专用于隔离战斗策略贡献）：
  - **营火（`rest_site`）**：血量 `< 60%`（或第 13 层后临近 Boss 时 `< 75%`）回血（`HEAL`）；否则优先遗物动作（`DIG`/`LIFT`）再锻造（`SMITH`，优先升级 `Bash`/`Armaments`/`Inflame`/`PrimalForce`/`ShrugItOff` 等）。
  - **地图路线（`map`）**：结合可见节点类型与未来 4 层前瞻统计打分：血量 `< 62%` 偏营火避精英；血量 `≥ 70%` 且牌组 `≥ 12` 张优先走精英拿遗物；金币 `≥ 150` 偏商店。
  - **战后奖励（`rewards`）**：金币、遗物、空槽药水全拿；卡牌按静态梯队表 `CARD_TIERS`（重复 ≥2 张扣分）打分，高于随卡组膨胀提高的门槛（52 / 68 / 80）才拿，否则跳过。
  - **商店（`shop`）**：固定按「删打击/诅咒 → 买便宜遗物 → 买高分牌 → 第 10 层后买便宜药水 → 离开」执行。
  - **`?` 问号事件（`event`）与 Neow/选牌弹窗**：血量 `< 40%` 时尽量找安全/退出/回血关键词，否则默认选第 0 项；删牌优先扔诅咒 → `StrikeIronclad` → `DefendIronclad`。这些静态规则的短板（不懂 Boss 针对、不懂卡组遗物协同、事件过粗）将交由 **Stage 5 宏观决策 RL** 逐项攻克。
- **140 盲测种子 6 臂对照实测**（报告见 [`experiments/stage4_fullrun/summary.md`](../experiments/stage4_fullrun/summary.md)）：
  - `Random Combat`：**0.0%**（0/140，均层 5.04）
  - `Stage2 Heuristic Combat`：**7.1%**（10/140，均层 12.29，进 Boss 43.6%）
  - `Stage2 PPO sparse (ONNX)`：**19.3%**（27/140，均层 13.82，进 Boss 56.4%，进 Boss 药水 0.62）
  - `Stage2 PPO sparse + 药水保留`：**25.7%**（36/140，进 Boss 65.7%，进 Boss 药水 1.02）
  - `Stage2 PPO hp_penalty (s2)`：**25.7%**（36/140，进 Boss 62.1%，进 Boss 血量 62.4）
  - **`Stage2 PPO hp_penalty (s2) + 药水保留`**：**35.7%**（50/140，均层 **14.73**，进 Boss **70.7%**，Boss 转化率 **50.5%**，进 Boss 药水 **1.08**）
    - vs 规则战斗基线：**`+28.6%`**（5× 提升，95% CI `[+20.7%, +35.7%]`）
    - vs 朴素单场 `sparse` PPO：**`+16.4%`**（95% CI `[+8.6%, +24.3%]`）
    - 按 Boss 转化率：`THE_KIN_BOSS` 57.6%、`CEREMONIAL_BEAST_BOSS` 53.3%、未见 Boss `VANTOM_BOSS` 41.7%
- **整局冠军 ONNX 导出**：已将 `stage2_ppo_hp_penalty/seed_2/best.pt` 导出至 [`experiments/stage4_combat_package/`](../experiments/stage4_combat_package/)（120 快照 Top-3 100% 对齐，CPU P95 `0.210 ms`，跑完 140 整局仅需 2.2 秒）。

---

# Stage 5 · 宏观决策 RL：选牌、路线、营火、商店与事件（35.7% → 77.1%）

## Stage 5 导读：数据流与算法架构
- **分层整局环境（[`python/sts2_rl/stage5/run_env.py`](../python/sts2_rl/stage5/run_env.py)）**：8 进程并行在真实 `sts2-core::Run` 中运行，战斗房全部使用冻结的 Stage 4 冠军 ONNX 策略（`hp_penalty s2` + 药水保留，0.155 ms），吞吐约 **550 宏观决策/秒**。
- **网络架构（[`python/sts2_rl/stage5/model.py`](../python/sts2_rl/stage5/model.py)）**：`MacroCandidateActorCritic`（195,618 参数）——卡牌/遗物/药水 Embedding + 遗物/药水 DeepSets + 135 维整局摘要（含可见 Boss 独热与牌库构成）+ Cross-Candidate Context 横向对比同屏候选；训练前通过全部 6 项掩码/置换/梯度不变性校验。
- **三档递进 + BC vs 纯从零 PPO 消融（140 盲测种子，[`experiments/stage5_macro/summary.md`](../experiments/stage5_macro/summary.md)）**：
  - Stage 4 规则宏观基线：**35.7%**（50/140，进 Boss 70.7%，Boss 转化 50.5%）
  - Tier 1 仅选牌/跳过 RL（BC+PPO）：**36.4%**（`+0.7%`）
  - Tier 2 选牌+路线+营火 RL（BC+PPO）：**41.4%**（`+5.7%`，进 Boss 77.1%）
  - Tier 3 全宏观 RL（BC+PPO s0 / s1）：**63.6% / 68.6%**（`+27.9% / +32.9%`）
  - **Tier 3 全宏观 RL（纯从零 Scratch PPO）**：**77.1%**（108/140，**`+41.4%` CI `[+31.4%, +51.4%]`**，均层 **16.69**，进 Boss **93.6%**，Boss 转化 **82.4%**，其中未见 Boss `VANTOM_BOSS` 转化率高达 **88.4%**！）
- **行为审计核心发现**：
  1. **商店狂囤药水（购药 6 → 68，11×）**：主动多走 3× 商店买药水，带着 **76.0 血 + 2.11 瓶药水**进 Boss 喂给战斗模型；
  2. **路线控战损 + 安全 `?` 事件**：减少硬刚精英，增走营火/商店，事件改选安全项；
  3. **真实排错与 BC 预热解释**：`Behavioral Cloning`（BC 预热）是先用规则专家轨迹做监督学习初始化权重再接 PPO；但当进度奖励足够顺滑时，BC 抄得太死反而压低探索熵、把 PPO 困在规则偏见里，而纯从零 PPO 反而拿到 77.1% 且全程零循环，已干净导出至 [`experiments/stage5_macro_package/`](../experiments/stage5_macro_package/)（784 KB，120 快照 Top-3 100% 对齐，CPU P95 `0.124 ms`）。
- **诚实能力边界（Stage 1–5 现状：能做什么 vs 还不能做什么）**：
  - **已跑通**：铁甲战士 A0 第一幕整局端到端全通（77.1% 盲测通关率）；战斗内全 85 卡/126 遗物/48 药水/动态 `card_preview`/选牌弹窗均已建模；宏观上选牌、地图前瞻、营火、商店价格/打折与 Boss 感知均已编码。
  - **已知盲区**：① **`?` 问号事件尚未编码具体事件 ID 与选项效果**（当前只看选项下标，靠统计规律避开高风险第 0 项）；② 战斗 AI 暂无多步前瞻算棋（→ **Stage 6**）；③ 宏观策略只以打通 Act 1 为目标，二三幕长期发育、高进阶 A1–A10 与其他 4 角色尚未训练（→ **Stage 7**）；④ 实机 Avalonia 窗目前仅接战斗 ONNX，未接宏观 ONNX。

---

# Stage 6 · 三幕全流程打通与瓶颈诊断（Act 1 → Act 2 → Act 3）

- **端到端连通性（[`contracts/stage6_3act_seeds.json`](../contracts/stage6_3act_seeds.json) + [`python/sts2_rl/stage6/`](../python/sts2_rl/stage6/)）**：在 `sts2-core::Run` 上跑通完整 3 幕 51 层流程（`OVERGROWTH → HIVE → GLORY → The Architect Victory`），**0.0% 崩溃、0.0% 卡死、0.0% 截断**，100 盲测三幕仅需 2.6 秒，并导出 906 KB 三幕宏观 ONNX（[`experiments/stage6_3act_package/`](../experiments/stage6_3act_package/)）。
- **100 盲测三幕基线漏斗（[`experiments/stage6_3act/summary.md`](../experiments/stage6_3act/summary.md)）**：
  - Zero-Shot `Stage4 战斗 + 规则宏观`：Act 1 `33%` → Act 2 `1%` → **三幕 Victory `1%`**（均层 `18.59`，死因 A1/A2/A3 = `67/32/0`）
  - Zero-Shot `Stage4 战斗 + Stage5 Act1 宏观`：Act 1 `69%` → Act 2 **`6%`** → **三幕 Victory `0%`**（均层 `24.79`，死因 `31/63/6`）
  - Stage 6 `三幕宏观 RL (s1, 240K)`：Act 1 **`70%`** → Act 2 `5%` → **三幕 Victory `0%`**（均层 **`25.03`**，死因 **`30/65/5`**）
- **核心死因诊断**：踏入 Act 2 的对局中 **93% 阵亡在第二幕 Hive**，精确锁定两大根因：① **战斗 ONNX 从未训过 Act 2/3 怪物与 Boss**（主要杀手：`THE_INSATIABLE_BOSS`、`BOWLBUGS_NORMAL`、`KAISER_CRAB_BOSS`、`CHOMPERS_NORMAL`、`ENTOMANCER_ELITE`）；② 进二幕时平均 **20.0 张牌里仅有 `0.5` 张升级牌 + `4.3` 张打击**。

### 接下来（Stage 7 · 专项优化实验室：同 100 三幕种子逐项测 Δ 收益）
- **7A · 多幕战斗 RL 专项微调（已完成 ✓，见下方详情）**；
- **7B · 公平信息集限时搜索（`Combat::determinize`）**：核心引擎已在 [`python/sts2_rl/stage7_opt/infoset_search.py`](../python/sts2_rl/stage7_opt/infoset_search.py) 就绪（第一幕已实测 210 Boss 战 `74.3% → 85.7% [+11.4%]`、140 第一幕整局 `77.1% → 86.4% [+9.3%]`，[`experiments/stage7a_search/summary.md`](../experiments/stage7a_search/summary.md)），随后接入 100 三幕种子测净增量与延迟成本；
- **7C · `?` 问号事件语义 + 二/三幕 Boss 专属词表升级**；
- **7D · 后期构筑发育（锻造/删牌/Boss 遗物）+ 高进阶（A1–A10）与全 5 角色扩展**。

---

# Stage 7A · 多幕战斗 RL 微调与真实排错手记（Overgrowth + Hive + Glory）

## 1. 训练数据与防遗忘微调方案
- **训练数据（[`python/sts2_rl/stage7_opt/train_7a_combat.py`](../python/sts2_rl/stage7_opt/train_7a_combat.py)）**：扩展 `src/main.rs` 独立战斗桥覆盖全部 4 幕 80 个遭遇战；7A 训练覆盖三幕主线全 60 个遭遇战（Overgrowth 22 + Hive 20 + Glory 18），混入 **356 个从互不重叠三幕对局中真实采集的二/三幕开局状态**（20%）+ 4 套铁甲战士成长构筑（力量 / 壁垒格挡 / 消耗过牌 / 易伤节奏，80%，其中保留 28% 第一幕锚定防遗忘）。
- **防遗忘微调四件套**：从 `stage2_ppo_hp_penalty/seed_2/best.pt`（344K 参数）零改动热启动 + **前 12 轮 Critic-Only Warmup** + 低微调学习率（`7e-5 → 1e-5`）与低熵（`0.005 → 0.001`）+ 紧 KL 早停（`0.015`）+ **有界战败伤害进度塑形**（战败 `-1.0 + 0.30 × 敌方掉血比例 ∈ [-1.0, -0.70]`，严格低于获胜区间 `[+0.65, +1.0]`）。

## 2. 7A 排错迭代 Metrics 瀑布表（每修一个坑的真实增幅）

| 迭代步骤 / 修复问题 | 核心衡量指标 | 修复前 (Before) | 修复后 (After) | 净增幅 (Δ) |
| --- | --- | ---: | ---: | ---: |
| **Step 1 · 坑 #1**：Rust 终端态 `Ovicopter` 断言崩溃 | 60 遭遇压力测试 / 训练吞吐 | 第 17s 崩溃 (0 步) | **1,200 场 0 崩溃** | **解除阻断 (~780 sps)** |
| **Step 2 · 坑 #2**：0% Boss 死区 + 遗忘 → v2 防遗忘 | 240 场 Dev（A1 / A2 Hive） | A1 75.0% · A2 49.0% | **A1 91.7% · A2 71.0%** | **A1 +16.7% · A2 +22.0%** |
| **Step 3 · 坑 #3**：过滤未映射事件怪采集报错 | 真实三幕对局实战开局采集 | 第 31s 报错中断 | **356 条干净实战开局** | **可用率 0% → 100%** |
| **Step 4 · 7A 最终盲测**：独立 300 场 vs 锁定 100 场三幕 | 二幕独立胜率 / 三幕整局过二幕 | 独立 70.0% / 整局 5% | **独立 75.0% / 整局 5%–8%** | **独立 +5.0% · 整局 +0%~3%** |

### 4 个真实训练坑速览
1. **Rust 终端态 `Ovicopter` 断言崩溃（`a creature is added outside of combat`）**：玩家阵亡导致 `s.in_progress == false` 后，`src/main.rs::observe_combat()` 仍对存活召唤怪调用 `s.intents(id)` 干跑召唤逻辑触发断言 panic → 加入 `s.in_progress` 守卫（提交 `5cbdcae`），通过全 60 遭遇 × 20 局 = **1,200 场压力测试（0 panic / 0 unsupported）**。
2. **v1 无解 Boss 死区 + 缺少 Critic Warmup 导致灾难性遗忘**：v1 随机拼凑的二/三幕卡组打 320–512 HP Boss 0/55 全败（纯 `-1` 噪声）且 `ent=0.015` 吹大熵值，导致一幕胜率从 `88.3%` 掉至 `75.0%` → 升级 v2（真实采集 + 4 套成长构筑 + Critic Warmup 12 步 + 有界伤害塑形）后彻底消除遗忘（一幕盲测稳住 `89.0%`，二幕 Hive 提升 `+5.0%`）。
3. **真实对局采集混入未映射事件怪（`MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER`）**：在采集器中按 `valid_encounters` 白名单过滤，干净保留 356 条实战开局。
4. **核心科学发现（为什么独立二幕战斗 `+5.0%`，但三幕整局过二幕仍停在 `5%–8%`？）**：精确 A/B 实验证伪了“纯微调战斗就能打穿三幕”的直觉，定量揪出两个更深瓶颈：① **11 个核心机制全塌缩为 `__UNKNOWN__`（0 号槽）**——二/三幕 Boss 机制（`Sandpit` 沙坑、`FranticEscape` 仓皇逃窜、`CrabRage` 蟹之怒、`BackAttack L/R` 后方攻击、`Reattach` 接续、`WitheringPresence` 凋萎存在、`Adaptable` 适者生存）与红卡后期能力（`Plating` 覆甲、`Inferno` 狱火、`CrimsonMantle` 绯红披风、`Cruelty` 残酷），网页版均支持鼠标 Hover 查看完整机制卡片；② **进二幕卡组太弱**（当前宏观进二幕平均仅 0.5 张升级牌 + 4.3 张打击）。

## 3. 实测结果与 ONNX 导出验证
- **独立 300 场多幕盲测（[`contracts/stage7a_combat_seeds.json`](../contracts/stage7a_combat_seeds.json)）**：Stage 4 ONNX `73.0%`（A1 `88.0%` / A2 `70.0%` / A3 `61.0%`）→ **Stage 7A ONNX `74.7%`（`+1.7%`）**（A1 **`89.0%`**, A2 Hive **`75.0%` (+5.0%)**, A3 `60.0%`）。
- **锁定 100 粒三幕完整对局（[`experiments/stage7a_multiact_eval/summary.md`](../experiments/stage7a_multiact_eval/summary.md)）**：
  - `Stage 6 基线 (S4 战斗 + S6 宏观)`：Act1 `70%` / Act2 `5%` / Victory `0%`（均层 `25.03`）
  - `7A 战斗 + Stage 6 宏观`：Act1 **`71%`** / Act2 `5%` / Victory `0%`（均层 **`25.35`**）
  - `7A 战斗 + Stage 5 宏观`：Act1 `67%` / Act2 **`8%` (+3%)** / Victory `0%`（均层 `25.18`）
  - `7A 战斗 + 规则宏观`：Act1 `37%` / Act2 `4%` / Victory **`1%`**（均层 `19.74`）
- **ONNX 导出（[`experiments/stage7a_combat_package/`](../experiments/stage7a_combat_package/)）**：`1.3 MB`，120/120 快照 `Top-1 = 100.0%` / `Top-3 = 100.0%`，CPU P95 **`0.205 ms`**，100% 无缝兼容 Stage 3 实机桌面悬浮窗。
