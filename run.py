"""
highway-env 演示：多场景 + 规则 Agent + 截图/录像
==================================================
highway-env（Farama 基金会）是业界标准的决策规划仿真环境（Gymnasium API）。
本脚本演示：
  - highway-v0    高速：规则 Agent（跟车/变道/超车）
  - merge-v0      匝道汇入
  - roundabout-v0 环岛
  - intersection-v0 路口
  - parking-v0    停车场（"目的地"任务：驶入停车位）

用法：
    .venv/bin/python run.py highway           # 高速规则驾驶（截图到 output/frames/）
    .venv/bin/python run.py parking           # 停车场（目标停车位）
    .venv/bin/python run.py all --steps 300   # 全部场景截图
    .venv/bin/python run.py highway --human   # 弹窗实时观看

之后用 overlay_yolo.py 给截图叠加 YOLO 检测框。
"""

import argparse
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401  注册环境
import numpy as np

SCENARIOS = ["highway", "merge", "roundabout", "intersection", "parking"]


def rule_agent(obs):
    """高速规则策略（基于自车坐标系观测）：
    - 前方有车太近 → 尝试左/右变道 → 都不行就减速
    - 前方畅通 → 加速
    观测行 = [presence, x, vx, y, vy, cos_h, sin_h]（自车为第 0 行）
    """
    front = None
    for v in obs[1:]:
        if v[0] == 1 and 0 < v[1] < 40:      # 存在且在本车前方 40m 内
            if front is None or v[1] < front[1]:
                front = v
    if front is None:
        return 3                             # FASTER
    if front[1] < 12:
        return 4                             # 太近了直接减速
    left_clear = not any(v[0] == 1 and abs(v[1]) < 35 and v[2] > 1.5 for v in obs[1:])
    right_clear = not any(v[0] == 1 and abs(v[1]) < 35 and v[2] < -1.5 for v in obs[1:])
    if left_clear:
        return 0                             # LANE_LEFT
    if right_clear:
        return 2                             # LANE_RIGHT
    return 4                                 # SLOWER


def make_env(scenario, human=False):
    env_id = f"{scenario}-v0"
    mode = "human" if human else "rgb_array"
    env = gym.make(env_id, render_mode=mode)
    # 调稀车流，保证演示能多跑几步而不是一开局就撞
    cfg = env.unwrapped.config
    if scenario != "highway":
        cfg["vehicles_count"] = min(cfg.get("vehicles_count", 10), 6)
        cfg["duration"] = 40
    return env


def run_scenario(name, steps, human, out_dir):
    env = make_env(name, human)
    obs, info = env.reset()
    out_dir.mkdir(parents=True, exist_ok=True)

    total_reward = 0.0
    collisions = 0
    frames = []
    is_discrete = isinstance(env.action_space, gym.spaces.Discrete)
    for i in range(steps):
        if name == "highway":
            action = rule_agent(obs)
        else:
            # 离散空间用 IDLE；连续空间（如 parking）用零动作
            action = 1 if is_discrete else np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if info.get("crashed"):
            collisions += 1
            if not human:
                break                            # 撞了就停，保留撞前画面
        if not human and i % 5 == 0:
            frame = env.render()
            frames.append((i, frame))
        if terminated or truncated:
            break

    for i, frame in frames:
        fp = out_dir / f"{name}_{i:04d}.png"
        import matplotlib.image as mpimg
        mpimg.imsave(fp, frame)
    print(f"[{name}] 运行 {i + 1} 步 | 总奖励 {total_reward:.2f} | 碰撞 {collisions} | 截图 {len(frames)} 张 -> {out_dir}")
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="all", help="highway/merge/roundabout/intersection/parking/all")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--human", action="store_true", help="弹窗实时观看")
    ap.add_argument("--out", default="output/frames")
    args = ap.parse_args()

    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    out_dir = Path(args.out)
    for n in names:
        run_scenario(n, args.steps, args.human, out_dir)


if __name__ == "__main__":
    main()
