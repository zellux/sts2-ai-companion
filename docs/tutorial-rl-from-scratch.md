# 手把手用《杀戮尖塔 2》从零写一个强化学习战斗 AI（第一部分：从模拟器到 ONNX 模型包）

> 本文是一份边写代码、边学强化学习（RL）的实战教程。我们**假设底层的 STS2 战斗模拟器已经现成可用**，只聚焦在「如何把单场卡牌战斗建模成强化学习问题、设计观测与动作掩码、搭建可信评估与基线、依次手写 REINFORCE / 参照 MaskablePPO / 手写 PyTorch PPO + GAE、做奖励消融并导出 ONNX 模型包」。
>
> 本文覆盖项目当前进度（M1 + M2 + M3 前置导出），所有代码、命令与实验数据均来自本仓库实测结果。

---

## 目录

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

## 10. 目前做到了哪里，下一部分要做什么

到这一步，我们已经完成了强化学习从建模到模型包交付的完整闭环：
- 学会了把动态动作的卡牌游戏建模成带严格掩码的 POMDP；
- 搭建了互斥种子评测、基线对比、Bootstrap 置信区间和确定性失败回放；
- 从手写 REINFORCE（验证掩码与梯度）→ SB3 `MaskablePPO` 参照 → 手写向量化 PyTorch PPO + GAE → 掉血惩罚消融 → ONNX 模型包对齐验证。

**诚实的边界说明**：目前模型只针对「铁甲战士、进阶 0、初始卡组、满血开局、第一幕普通战斗」。在这个子集上胜率已经饱和在 100%，接下来教程的第二部分可以沿两条线继续推进：
1. **实机落地（M3）**：写 C# 只读 Mod 采集游戏快照 + Avalonia 置顶建议浮窗，用 `experiments/model_package/test_cases.json` 验证 C# 与 Python 编码器和 ONNX 排序 100% 一致；
2. **拉高策略上限（M4）**：开放随机低血量开局、第一幕精英与 Boss、更多铁甲战士卡牌与药水、再到变长实体编码与整局选牌/路线决策。
