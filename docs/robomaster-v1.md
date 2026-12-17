# Robomaster-v1 · 完整比赛训练

模拟器包 `RMUA_simulator_gym` 从 2.0.2 升至 2.1.0，同时注册两个 Gym ID。原 PPO 脚本默认保留 v0，选择 v1 时训练和训练内评估均使用完整比赛。两版沿用同一套状态、动作、过程奖励和网络权重格式。

| 行为 | Robomaster-v0 默认配置 | Robomaster-v1 |
| --- | --- | --- |
| `episode_step` | 128 | 0，关闭固定步数截断 |
| 双方在第 128 步后仍有机器人存活 | 保存下一状态供 Critic 自举，随后重置环境 | 在同一局继续第 129 步 |
| PPO 达到 `target_step`，比赛仍在继续 | 保留当前局面，更新后继续采样 | 保留当前局面，更新后继续采样 |
| 阵亡 | 结束该机器人的轨迹 | 结束该机器人的轨迹 |
| 比赛结束 | 团灭、比赛时钟到期或步数截断 | 团灭或比赛时钟到期，默认上限 180 秒 |

## 采样与终止

以第 125 步恰好收满一批数据为例。PPO 用第 125 次动作后的观测自举，计算回报与 GAE，更新参数。下一轮从同一局的第 126 步开始，沿用各存活机器人的 LSTM 记忆。只有比赛真正结束，向量环境才重置。对于第 128 步，v1 没有额外的自举、更新或重置操作。

原 PPO 使用无限时域折扣目标，真实终止后未来奖励为零。v1 既保留这个目标，又能直接采样长局后期的状态。默认 `target_step=65536` 指原始长训配置下所有并行环境合计的有效机器人动作数。LSTM 默认展开 8 步，这只控制梯度传播长度。

在 v1 中，训练回报跨批次累计。某一批没有完赛时，胜率日志为 `null`。更新时重放跨机器人或跨局的序列片段会恢复下一条轨迹记录的输入记忆，避免沿用上一条轨迹的记忆。该处理不改变 Critic 的自举目标。比较历史结果时，应同时注明环境版本及评估协议。

## 使用方法

在本分支的项目根目录使用已安装依赖的 Python。若环境里已有旧版模拟器，可用 `python -m pip install --no-deps -e ./robomaster2D` 更新本地安装。

```python
import gym
import robomaster2D

env = gym.make("Robomaster-v1")
observations, info = env.reset()
assert env.args.episode_step == 0
env.close()
```

使用 GPU 做一次短训练，再评估生成的权重。

```bash
python scripts/reproduce.py train --env-id Robomaster-v1 --run-name v1-smoke
python scripts/reproduce.py evaluate --env-id Robomaster-v1 \
  --checkpoint reproduction_runs/v1-smoke/actor.pth --episodes 10
```

启动一亿步长训时可运行以下命令。添加 `--no-lstm` 可训练前馈策略，需为每次实验指定独立的输出目录。

```bash
python scripts/run_full_training.py --env-id Robomaster-v1 --output-dir ~/runs/ppo-v1
```

训练配置和长训清单记录 `env_id`，恢复训练时需沿用原版本。`--resume` 重新创建模拟器，只恢复模型、优化器和进度。跨批次延续对局限于同一个训练进程。若要用同一份权重在 128 步时评估，显式选择 `--env-id Robomaster-v0 --episode-steps 128`。

## 测试

```bash
python -m unittest discover -s tests -v
```

[集成测试](../tests/test_full_match_env.py) 在真实模拟器上检查 v0 和 v1 的步数边界、策略更新前后的记忆、截断自举值、按轨迹重放的动作概率和比赛计时结束时的重置。
