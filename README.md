# STS2 AI Companion

目标是用《杀戮尖塔 2》学习强化学习，并让自己训练的策略在 Windows 和 macOS 的真实单人对局里提供建议。

**Stage 1（初始卡组普通战）与 Stage 2（85 张铁甲战士全卡池 / 126 遗物 / 48 药水 / 选牌弹窗 / 第一幕精英与 Boss）训练与 ONNX 导出均已完成。** 详见[模拟器选型](docs/simulators.md)、[开发与学习路线](docs/roadmap.md)，以及手把手实战教程（[Markdown 版](docs/tutorial-rl-from-scratch.md) / [交互式 HTML 版](docs/tutorial-rl-from-scratch.html)）。

## 第一个可玩的版本

先做铁甲战士、进阶 0、第一幕普通战斗。玩家每出一张牌，助手就重新列出最多三个建议，标明牌、目标或结束回合。玩家自行操作。遇到未支持的卡牌、机制或版本时，助手暂停建议并说明原因。

## 技术路线

- **训练**直接调用 Spireborn 的 Rust 核心，计划用 Gymnasium 封装单场战斗，在 Python 里实现并评估带合法动作掩码的 PPO。
- **部署**由只读 C# Mod 导出可见局面和合法动作，独立桌面进程在本地用 ONNX Runtime 推理。玩家端无需安装 Python、训练模拟器或配置 GPU。
- **验证**用同一批游戏回放检查模拟器、训练编码器与桌面端的动作映射。模型只支持通过验证的游戏版本和场景。

## 运行离线实验

需要 Rust 1.99+ 和 Python 3.9+。首次获取依赖时在项目根目录执行下列命令，已有对应版本的 third_party/spireborn 时跳过前两行。

```sh
git clone https://github.com/ullnorse/spireborn.git third_party/spireborn
git -C third_party/spireborn checkout --detach 4fccb0e1718041f56368b93ffb83af4d0a231eed
cargo build --release --locked
python3 python/check.py
```

在 python 目录中启动 Python，试着选一张牌并观察状态变化。

```python
from combat import Combat

with Combat() as env:
    state = env.reset(seed=0, encounter=0)
    print(state["hand"], state["actions"])
    after = env.step(1)
    print(after["energy"], after["enemies"])
```

step 接受当前 actions 的下标，每一步都要重新读取列表。play 动作的 slot 指当前手牌位置，target 对应敌人 id，空值表示无需指定目标。终局状态为 won 或 lost。详见[接口与实测记录](docs/simulators.md#spireborn)。
