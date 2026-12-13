# 完整 PPO+LSTM 训练

本实验从零训练到 100,000,000 个机器人 transition，种子 1。基于性能提交 f8afde4，保留原 PPO/GAE、net_dim=256、gamma=0.998、lr=2e-4、batch=8192、target_step=65536、repeat=4、LSTM hidden=256、sequence_length=8、reward_scale=0.5、无 self-play、无额外熵奖励。对手为原进攻/撤退型，每局等概率选择。

调度设置采用已验证的 16 个采样环境、2 个评估环境、Torch CPU 线程 2、BLAS/OMP/MKL 各 1。原 demo 对应 10/10 个环境、8 个 Torch CPU 线程；这些是本次提速调度差异。训练回合保持 128 步，不将完整比赛长度混入训练规则。

已包含 LSTM 评估记忆、recurrent minibatch 索引、保存时误载入旧 Critic 优化器的修复，以及通过一致性测试的仿真向量化。它是修复后的代码训练复现，不是对历史 bug 逐位复刻。

启动：

```bash
python scripts/run_full_training.py --output-dir /path/to/results
```

监督器只接受干净、已提交的源码；manifest.json 记录实际源码 commit/tree、命令与依赖。每轮保存模型、优化器、步数及 SHA-256 完整性清单；首轮和每约 100 万步保留一个恢复快照。原历史权重不会被覆盖。曲线每轮更新。

如需停止，创建运行目录下的 stop 文件，当前轮结束后保存退出。继续训练时使用同一命令加 --resume；监督器先验证最新检查点，若损坏则回退到最近的完整恢复快照。恢复权重、优化器、累计步数和最佳奖励，仿真轨迹与随机数流重新开始。不会配置 Windows 重启后自动执行。

达到 1 亿步后，自动对最佳、最后及历史模型进行固定种子 10001–10100 的对照评估；完整比赛与 128 步协议分别保存，并评估 elite 及每步清空记忆的变体。最佳模型依据训练内评估奖励选择，不等同于最高胜率。
