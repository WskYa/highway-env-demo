"""
H1：用 PPO 强化学习教自动驾驶（避让 + 变道）
=============================================
对比实验：
  - 规则 Agent（人写死的 if-else）
  - PPO Agent（神经网络自己学：跟车/避让/变道/超车）

奖励设计（highway-env 内置 + 微调）：
  - 保持高速奖励（reward_speed_range）
  - 碰撞惩罚（collision_reward）
  - 靠右行驶奖励（right_lane_reward，引导规范变道）

用法：
    .venv/bin/python train_rl.py train --timesteps 100000   # 训练
    .venv/bin/python train_rl.py eval                       # 对比评估 + 截图
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
from stable_baselines3 import PPO

MODELS_DIR = Path("models")
OUT_DIR = Path("output")
EPISODES = 20          # 评估回合数


def make_env(render_mode=None, default_config=False):
    """训练用微调配置；评估用默认配置（更密车流，同时测试泛化）"""
    env = gym.make("highway-v0", render_mode=render_mode)
    if default_config:
        return env
    cfg = env.unwrapped.config
    cfg.update({
        "reward_speed_range": [20, 30],     # 鼓励保持高速
        "collision_reward": -5.0,           # 碰撞重罚（教避让）
        "right_lane_reward": 0.8,           # 靠右行驶（教规范变道）
        "lanes_count": 4,
        "vehicles_count": 15,
        "duration": 30,
        "vehicles_density": 1.2,
    })
    return env


def train(timesteps: int):
    env = make_env()
    model = PPO(
        "MlpPolicy", env,
        learning_rate=5e-4, gamma=0.9, n_steps=2048, batch_size=256,
        verbose=1, seed=42,
    )
    t0 = time.time()
    model.learn(total_timesteps=timesteps, progress_bar=False)
    dt = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    model.save(str(MODELS_DIR / "ppo_highway"))
    env.close()
    print(f"训练完成: {timesteps} 步, 用时 {dt:.0f}s -> {MODELS_DIR / 'ppo_highway.zip'}")


def rule_agent(obs):
    """高速规则策略（与 run.py 一致，作为基线）
    前车在 60m 内且更慢 → 尝试变道；被夹 → 减速"""
    front = None
    for v in obs[1:]:
        if v[0] == 1 and 0 < v[1] < 60:
            if front is None or v[1] < front[1]:
                front = v
    if front is None:
        return 3
    if front[1] < 12:
        return 4
    left = not any(v[0] == 1 and abs(v[1]) < 50 and v[2] > 1.5 for v in obs[1:])
    right = not any(v[0] == 1 and abs(v[1]) < 50 and v[2] < -1.5 for v in obs[1:])
    if left:
        return 0
    if right:
        return 2
    return 4


def safety_shield(obs, action, brake_threshold=12.0, lane_threshold=25.0):
    """安全兜底层（三级策略，对应你说的"保守-激进"）：
    - 前方 25m 内有慢车 → 激进：先试主动变道（左→右），成功就换
    - 变道不通 → 保守：减速跟随
    - 距离 < 12m → 最后防线：强制急刹（无论如何不撞）
    学习模型只提建议，最终安全由这层规则兜底（借鉴 RSS / 最小风险机动）。
    """
    front = None
    for v in obs[1:]:
        if v[0] == 1 and 0 < v[1] < lane_threshold and v[2] < 0:
            # 前方且相对速度 < 0（在靠近）
            if front is None or v[1] < front[1]:
                front = v
    if front is None:
        return action
    if front[1] < brake_threshold:
        return 4                      # 最后防线：急刹
    left_clear = not any(v[0] == 1 and abs(v[1]) < 40 and v[2] > 1.5 for v in obs[1:])
    right_clear = not any(v[0] == 1 and abs(v[1]) < 40 and v[2] < -1.5 for v in obs[1:])
    if left_clear:
        return 0                      # 激进：主动左变道
    if right_clear:
        return 2                      # 激进：主动右变道
    return 4                          # 保守：都堵了，减速


def evaluate(policy, label: str, capture=False):
    """跑 EPISODES 个回合（默认车流配置，同时测泛化），统计碰撞/均速/变道/奖励"""
    env = make_env(render_mode="rgb_array" if capture else None, default_config=True)
    stats = {"collisions": 0, "rewards": [], "speeds": [], "lane_changes": []}
    out_dir = OUT_DIR / f"eval_{label}"
    if capture:
        out_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib.image as mpimg

    for ep in range(EPISODES):
        obs, info = env.reset()
        done, total_r = False, 0.0
        prev_lane = env.unwrapped.vehicle.lane_index[2]
        speeds, lane_changes, step = [], 0, 0
        while not done and step < 200:
            if label == "rule":
                action = rule_agent(obs)
            elif label == "ppo_shielded":
                action, _ = policy.predict(obs, deterministic=True)
                action = safety_shield(obs, int(action))
            else:
                action, _ = policy.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            speeds.append(info.get("speed", 0))
            lane = env.unwrapped.vehicle.lane_index[2]
            if lane != prev_lane:
                lane_changes += 1
            prev_lane = lane
            done = terminated or truncated
            if capture and ep == 0 and step % 8 == 0:
                mpimg.imsave(out_dir / f"ep0_{step:03d}.png", env.render())
            step += 1
        stats["collisions"] += 1 if info.get("crashed", False) else 0
        stats["rewards"].append(total_r)
        stats["speeds"].append(float(np.mean(speeds)) if speeds else 0)
        stats["lane_changes"].append(lane_changes)
    env.close()

    n = EPISODES
    summary = {
        "agent": label,
        "碰撞率": f"{stats['collisions']}/{n}",
        "平均回合奖励": round(float(np.mean(stats["rewards"])), 2),
        "平均速度(km/h)": round(float(np.mean(stats["speeds"])), 1),
        "平均变道次数": round(float(np.mean(stats["lane_changes"])), 1),
    }
    print(f"[{label}] " + " | ".join(f"{k}={v}" for k, v in summary.items()))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "both"])
    ap.add_argument("--timesteps", type=int, default=100000)
    args = ap.parse_args()

    if args.mode in ("train", "both"):
        train(args.timesteps)
    if args.mode in ("eval", "both"):
        model = PPO.load(str(MODELS_DIR / "ppo_highway"))
        results = [
            evaluate("rule", "rule"),
            evaluate(model, "ppo"),
            evaluate(model, "ppo_shielded", capture=True),
        ]
        (OUT_DIR / "comparison.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2))
        print("对比报告 -> output/comparison.json")


if __name__ == "__main__":
    main()
