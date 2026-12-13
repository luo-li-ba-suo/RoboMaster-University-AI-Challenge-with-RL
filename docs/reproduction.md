# RoboMaster 强化学习代码复现记录

完成日期：2026-12-13（Asia/Shanghai）。仓库已克隆到 `/home/qideng/projects/RoboMaster-University-AI-Challenge-with-RL`，本地分支为 `feat/elite-opponent-and-evaluation`。复现改动在本地分支维护，原始提交和历史模型仍在。

## 实测结果

使用仓库自带的 `actor_best.pth`，对手固定为进攻型 `handcrafted_enemy`（行为树/A*），策略采用确定性 argmax，双方各 2 台机器人。每局设置 Python、NumPy、Torch 种子，种子均为 1–100。该历史评估保留了旧引擎的跨局控制器状态，各局并非完全独立初始化；详见[失败复盘](elite-failure-analysis.md)。

| 评估协议 | 胜 / 负 / 平 | 胜率 | 95% Wilson 区间 |
| --- | --- | --- | --- |
| 仓库默认：最多 128 步，约 6.4 秒，提前按伤害结算 | 85 / 15 / 0 | 85% | 76.7%–90.7% |
| 完整比赛：关闭 128 步截断，保留 180 秒上限和团灭终止 | 97 / 3 / 0 | 97% | 91.5%–99.0% |

两组使用完全相同的权重和种子序列，显式配置只修改 `episode_step`，奖励、物理、伤害和地图规则保持原样。完整比赛可在团灭时提前结束，不代表每局都运行到 180 秒。逐局记录见 [128步](results/pretrained-handcrafted-128.json)及[完整比赛](results/pretrained-handcrafted-full-100.json)。

[原 README](https://github.com/luo-li-ba-suo/RoboMaster-University-AI-Challenge-with-RL) 写明胜率可达 92%，但没有完整的种子、比赛长度、版本与权重对应记录。本次完整比赛实测 97%，不能将它写成“精确复现了当年的 92%”；本次证明了历史策略能在当前环境中运行并取得较高胜率，也确认比赛长度明显影响结果。

## 原始版本与环境

- 源提交：`306df7cb95c489c1e78fbb1ec5b0ac45d576dbe7`（2023-07-02）。
- 权重：`scripts/results/models/2023-01-04_10-22-01/actor_best.pth`。
- 权重 SHA-256：`005d872ac90147b794429258258849f73f03b3160fa3f7f3a2324135b4b32ebb`。
- 与 actor_best 内容相同的带步数文件：`无字节完全相同的步数文件，无法仅凭文件名确定训练步数`。
- Ubuntu 24.04 / WSL2；Python 3.12.3；PyTorch 2.7.1+cu128 / CUDA runtime 12.8；RTX 5080。
- NumPy 1.26.4、Gym 0.23.1、Matplotlib 3.9.4、pygame 2.6.1。完整依赖版本见[环境版本](results/environment-freeze.txt)。
- 使用 [PyTorch 官方 CUDA 12.8 安装包](https://pytorch.org/get-started/previous-versions/)，未在 Ubuntu 安装 NVIDIA 显卡驱动。

仓库内 81 份 Actor 权重均为前馈网络＋一维卷积，不含 LSTM 参数；状态向量维度 74，雷达输入 6×30，动作维度为 `[3, 3, 3, 2, 2]`。当前 demo 的 LSTM 开关与入库权重结构不同，评估脚本会按权重自动选择结构，不会以随机初始化的 LSTM 参数凑出“兼容加载”。

## 已确认并修复的 LSTM 问题

`elegantrl_dq/agents/AgentPPO.py` 的 `MultiEnvDiscretePPO.evaluate()`，原始第 1018–1019 行每一步都执行：

```python
if self.if_use_rnn:
    rnn_state_trainers[env_id][n] = self.init_rnn_hidden_states()
```

已移入机器人死亡或本局结束的判断中。训练采样路径原本保留记忆，这个问题位于评估路径。因此不能直接断言“当年的 LSTM 没有学到东西”。

回归测试让两局各运行三步：期望传入的记忆为 `[0, 1, 2, 0, 1, 2]`。直接使用原始提交的 evaluate 方法会失败，修复后通过，详见[回归证据](results/lstm-regression-proof.json)。没有当年的 LSTM 权重，所以本次不提供虚构的修复前后性能提升数字。

## GPU 训练验证

保留原 PPO、GAE、LSTM、卷积和奖励逻辑，从零进行有限步数验证；采用 2 个训练环境、2 个评估环境、target_step=2048、batch_size=256、seed=1。

- 实际采样：4098 个机器人 transition（rollout 完成后退出，略超过设定的 4096）。
- 耗时：约 56.7 秒；设备 `cuda`。
- Actor 优化器更新：64 次。
- LSTM 参数存在，训练后所有 Actor 参数均为有限值。
- Actor、Critic、优化器状态均已保存；已重新加载 Actor 并完成一局 CUDA 推理。
- 保存目录：`reproduction_runs/train-smoke-lstm/`。

这次短训练验证的是训练链路，不代表从零收敛到了历史模型水平。按你的选择，没有启动长训练。

## 代码整理

- 新增 `scripts/reproduce.py`：固定种子的逐局评估、旧权重结构识别、JSON 结果、有限步数训练、原生 pygame 截图与 GIF。
- `scripts/demo.py` 抽出 `build_args()`，沿用原有超参数；新实验输出到独立目录。
- 修复 Gym reset 关键字参数兼容、打包时漏掉子包及资源、同名目录导致的 editable 导入冲突。
- 补齐 Python random 种子，保存并回收环境子进程，训练结束同时关闭评估环境。
- 修复 gamma 被位置参数误传到 `if_save` 的调用；训练函数返回结果，避免直接退出整个调用进程。
- 提供安装脚本、固定直接依赖和两项回归测试。没有重写仿真器或奖励函数。

## 在 Ubuntu 中运行

```bash
cd ~/projects/RoboMaster-University-AI-Challenge-with-RL
source .venv/bin/activate

# 完整比赛，100 个种子
python scripts/reproduce.py evaluate --reset-mode legacy --episodes 100 --episode-steps 0 --output reproduction_runs/full.json

# 仓库默认 128 步协议
python scripts/reproduce.py evaluate --reset-mode legacy --episodes 100 --episode-steps 128 --output reproduction_runs/128.json

# 一次新的短程训练；目录名已存在时会拒绝覆盖
python scripts/reproduce.py train --run-name my-lstm-check

# 原生渲染器生成截图和 GIF
python scripts/reproduce.py evaluate --reset-mode legacy --episodes 1 --record-dir reproduction_runs/replay --output reproduction_runs/replay.json

# 回归测试
python -m unittest discover -s tests -v
```

新环境可执行 `bash scripts/setup-reproduction.sh`。网络较慢时，可临时使用 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash scripts/setup-reproduction.sh`；CUDA PyTorch 仍从官方源安装。

训练完整超参数仍由 `scripts/demo.py` 提供。新入口默认是短训练，避免直接误启动原先 1 亿步的任务。历史权重继续保留在 `scripts/results/models/`。
