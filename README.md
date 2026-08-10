# 🛣️ highway-env 学习笔记（成熟开源驾驶环境）

> 📓 **学习笔记项目**：用行业标准的开源驾驶仿真环境 [highway-env](https://github.com/Farama-Foundation/HighwayEnv)
> （Farama 基金会维护，OpenAI Gymnasium 生态）学习**决策规划层**——这是我从"自研玩具模拟器"升级到"成熟平台"的一课。

## 为什么换平台（我的复盘）

在 [driving-sim](https://github.com/WskYa/driving-sim) 里我体会到了"从零造轮子"的成本：
物理模型、交通规则、场景都要自己写，而且怎么都写不过别人磨了 6 年的代码。
成熟平台的价值：**交通规则（跟车/变道/让行）内置、场景丰富、API 标准化、论文级生态**——
把省下的时间用来学真正的算法。

| 对比 | 我的 driving-sim | highway-env |
|---|---|---|
| 物理/驾驶模型 | 手写简化版 | 成熟运动学/动力学模型 |
| 交通规则 | 自己实现（修过 3 个 bug） | 内置（跟车、变道、路口让行） |
| 场景 | 1 个网格城市 | 10 种：高速/路口/汇入/环岛/停车/U型弯… |
| API | 自研 | Gymnasium 标准（RL 论文通用） |
| 用途 | 理解原理 + 仿真数据生成 | 决策规划算法实验（RL） |
| 结论 | **原理学习** | **算法实验** |

## 🎮 怎么跑

```bash
.venv/bin/python run.py all --steps 250        # 全部场景截图
.venv/bin/python run.py highway --human        # 弹窗实时观看（pygame）
.venv/bin/python overlay_yolo.py output/frames output/overlay   # 叠加 YOLO 检测
```

场景输出（`output/frames/` + `output/overlay/`）：
- **highway-v0**：高速多车道——规则 Agent（跟车/变道/超车），实测 36 步 0 碰撞
- **roundabout-v0**：环岛通行
- **intersection-v0**：十字路口（信号灯/让行）
- **merge-v0**：匝道汇入（最难的场景之一）
- **parking-v0**：停车场——连续控制，驶向目标停车位（"目的地"任务）

## 🤖 规则 Agent（我写的第一个驾驶策略）

highway-env 的观测是**自车坐标系**的运动学向量（每辆车一行）：
`[presence, x, vx, y, vy, cos_h, sin_h]` —— x 纵向、y 横向、vx 相对速度。

```python
def rule_agent(obs):
    front = 找前方 40m 内最近的车
    if 没有前车:      return FASTER
    if 前车 < 12m:    return SLOWER     # 太近，直接减速
    if 左侧车道空:    return LANE_LEFT  # 尝试变道
    if 右侧车道空:    return LANE_RIGHT
    return SLOWER
```

就这么 10 行规则，高速场景 36 步 0 碰撞。**但这就是"模块化规则"的天花板**——
换到环岛/汇入/路口，同样的规则立刻失效。这正是学 RL 的理由（下一阶段）。

## 👁️ 感知层接入（YOLO 叠加）

`overlay_yolo.py` 把 YOLO 检测框画到仿真渲染画面上：
- 59 帧检出 47 个目标（仿真画面是俯视风格化车辆，检测率比真实照片低）
- 这是 **sim-to-real gap 的又一次实证**：渲染风格 ≠ 真实图像分布
- 真接上感知：真实系统里决策层的输入来自感知输出，这里演示了"感知→决策"的数据流

## 🧭 学习路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| H0 | 跑通多场景 + 规则 Agent + YOLO 叠加 | ✅ |
| H1 | 用 **PPO/DQN（Stable-Baselines3）** 在 highway 训练 RL 驾驶策略，对比规则 Agent | ⬜ 计划 |
| H2 | 交叉口/汇入场景的 RL 训练（规则失效的地方） | ⬜ 计划 |
| H3 | 自定义场景：用 config 造自己的路网/车流（学 OpenSCENARIO 的思路） | ⬜ 计划 |
| H4 | CARLA（Linux/GPU 环境）——行业标准仿真器 | ⬜ 等机器 |

## 📓 学习记录

- **2026-08-10**：换到 highway-env。跑通 5 种场景；写了第一个基于运动学观测的规则驾驶策略（高速 36 步 0 碰撞）；把 YOLO 感知叠加到仿真画面（47 个检出/59 帧）。体会到三件事：① 成熟平台的交通规则模型省掉了我自研时的一堆 bug；② 观测空间（自车坐标系运动学向量）是决策算法的标准输入形式；③ 规则策略在单一场景有效、换场景就废——这是学 RL 的最佳动机。
