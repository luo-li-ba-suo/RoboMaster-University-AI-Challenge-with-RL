# 无 LSTM 对照实验

从 LSTM 完整训练源码 9bbe5c5 派生。关闭 config.if_use_rnn，保留 CNN、MLP、观察空间、动作空间、奖励、原混合对手和 PPO 超参数；从零训练到 1 亿个 transition，种子仍为 1。采样环境 16、评估环境 2，单线程 BLAS，target_step=65536、batch=8192、lr=2e-4、gamma=0.998、repeat=4。

这条路径沿用仓库现有的前馈 PPO 更新：随机有放回抽取 minibatch；LSTM 路径则是按序列打乱后无放回分批。因此它是仓库原生前馈/循环训练路径的对照，不是严格只改变网络层的因果消融。更新预算与其他超参数保持一致，最终差异不能全部归因于 LSTM。

监督器先等待原 LSTM 任务 training + 最终评估完成，随后自动开始，不中断原任务，不加载其权重。若前序任务失败或暂停，则标记阻塞并等待检查，不擅自跳过原实验。

直接训练入口增加 --no-lstm；完整监督器增加同名参数并自动使用独立运行目录。恢复时会核对网络结构，防止把 LSTM 检查点载入前馈模型。推理按实际权重自动识别结构。

命令：

```bash
python scripts/queue_full_training.py --predecessor-status /path/to/lstm/status.json --output-dir /path/to/feedforward/results
```

结果的固定种子仍为 10001–10100，完整比赛和 128 步协议分开保存，最终额外评估上一轮 LSTM 最佳模型以直接比较。只有一个训练种子，尚不能作多种子统计结论。
