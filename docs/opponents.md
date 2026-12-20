# 升级对手与观战

当前 `elite` 为 [v10](elite-opponent.md)，`elite-v9` 保留 [v9](elite-v9.md)，`elite-v8` 保留 [v8](elite-v8.md)，`elite-v7` 保留 [v7](elite-v7.md)，`elite-v6` 保留 [v6](elite-v6.md)，`elite-v5` 保留 v5，`elite-v4` 保留 v4，`elite-v3` 保留 v3，`elite-v2` 为 v2，旧版保留为 `elite-v1`。新版同协议验收：旧模型胜率73%→58%，v2对v1直接对战18胜2负，见[v2验收](elite-v2-validation.md)。

下面的97%/73%表格记录最初v1的legacy连续测试。

新增独立的 `elite` 对手，保留原来的 handcrafted、retreat 和 mixed 选择。没有改动血量、伤害、射程、速度、比赛结束规则或历史模型。

## 实测对照

同一份 actor_best 权重、相同种子序列 1–100、确定性策略、完整比赛（180 秒上限，可团灭提前结束）。旧引擎存在跨局控制器状态残留，单个种子并不完全定义初始状态；这些数字是保留原引擎行为的连续评估结果，详见[失败复盘](elite-failure-analysis.md)。以下胜负均从旧模型所在红方视角统计。

| 蓝方对手 | 红方胜 / 负 / 平 | 旧模型胜率 |
| --- | --- | --- |
| 原 handcrafted | 97 / 3 / 0 | 97% |
| Elite v1（历史legacy） | 73 / 25 / 2 | 73% |

新策略先用另一个开发种子区间 1001–1010 检查，再冻结策略并运行上面的 100 局验收；没有根据验收局逐个修改策略。该结果说明新对手对当前旧模型更难，不代表它在所有策略或所有地图上都更强。原基线已经保存，本次没有重复改造原对手。

详细决策流程、评分公式与参数见 [Elite 决策流程](elite-opponent.md)，失败原因与后续改进见[失败复盘](elite-failure-analysis.md)。

## 行为变化

- 双机器人共享优先攻击目标，兼顾残血、可见性和接近成本；目标死亡后切换，避免无效集火。
- 在交战距离内持续横移和调距，两台机器人采用相反绕行方向。
- 非直接交战时使用 A*，根据移动后的目标和周期重新规划，并沿路径当前位置前进。
- 对 9 种合法移动指令进行三步速度预测，避开障碍、墙壁和机器人；原控制器继续执行加速、限速、碰撞和自动瞄准。
- 使用原对手同样可读取的地图、机器人位置/血量和可见性，不读取模型内部或未来动作。

## 观战

支持通过 WSLg 启动原生实时窗口。红方是旧模型，蓝方是 elite；右侧 pause 按钮可暂停，关闭窗口结束观战。下面的观战命令最多连续运行 100 局。

聊天中的 `elite-match.gif` 是种子 1001 的完整比赛回放，红方获胜；它用于观看，不用于替代上表的 100 局统计。

在 Ubuntu 中重新打开：

```bash
cd ~/projects/RoboMaster-University-AI-Challenge-with-RL
source .venv/bin/activate
python scripts/reproduce.py evaluate --watch --opponent elite --episode-steps 0 --episodes 100
```

## 评估与训练入口

```bash
# 正式评估
python scripts/reproduce.py evaluate --opponent elite --episode-steps 0 --episodes 100 --output reproduction_runs/elite.json

# 先做短训练，指定一个尚不存在的运行目录名
python scripts/reproduce.py train --opponent elite --run-name my-elite-training

# 同时训练对抗旧进攻、撤退和 elite，环境每局随机选对手
python scripts/reproduce.py train --opponent mixed-elite --run-name my-mixed-training

# 保存原生画面
python scripts/reproduce.py evaluate --opponent elite --episode-steps 0 --episodes 1 --record-dir reproduction_runs/elite-recording --output reproduction_runs/elite-recording.json
```

训练入口默认仍使用旧 mixed 对手；只有传入 elite 或 mixed-elite 才启用新对手。短训练默认 4096 个机器人 transition，不会自动启动长期训练。评估的完整比赛选项与训练默认的 128 步 rollout 保持独立。

已完成一次对 elite 的 GPU PPO+LSTM 训练验证：2049 个 transition、32 次 Actor 更新、约 32.7 秒；模型已保存且参数有限。四项回归测试通过；另已验证实时窗口关闭能正常退出。此次未进行长期训练，也没有更新旧模型用于正式对照。

完整逐局记录见[原对手](results/pretrained-handcrafted-full-100.json)与[Elite](results/pretrained-elite-full-100.json)，训练摘要见 [Elite 短训练](results/elite-training-summary.json)。

新版elite及mixed-elite训练会清理每局控制器状态。评估默认clean；复现旧结果需显式传入legacy。
