# 环境吞吐优化实验

日期：2026-12-13。CPU 为 Ryzen 7 9800X3D（8 核 / 16 线程），GPU 为 RTX 5080。实验分支：`perf/simulator-throughput`，基于 `d840d4d`，未改动当前 GRPO 分支。

## 为什么没有直接加倍并发

上一轮完整训练约 87% 时间花在采样、7% 在网络更新、6% 在评估。原来有 10 个采样进程和 10 个评估进程，二者分阶段执行。默认设置下增加进程数并没有稳定提高吞吐。

每个仿真进程还可能启动数学库线程，造成进程和线程叠加抢占。因此先限制每个进程的 OpenBLAS/OMP/MKL 为 1 线程，再增加环境数。

## 完整训练短测

每组从零运行约 8192 个机器人 transition，target_step=8192、batch_size=8192、评估环境 2 个、评估 4 局、Torch CPU 线程 2 个；包含采样、网络更新和评估。运行耗时不含 Python/环境初始化，各组模型参数均有限且成功保存。

| 配置 | 机器人 transition/秒 | 训练阶段总耗时（秒） |
| --- | ---: | ---: |
| 原仿真，10 环境，默认数学库线程 | 223 | 36.73 |
| 原仿真，16 环境，数学库单线程 | 483 | 16.95 |
| 优化仿真，16 环境，数学库单线程 | 738 | 11.10 |
| 优化仿真，24 环境，数学库单线程 | 757 | 10.85 |

16 环境优化组合比同次测试原配置约快 **3.30 倍**。24 环境比优化后的 16 环境只增加约 2.6% 吞吐，初始化后整个进程耗时也没有明显优势，因此建议先用 16 个采样环境。

另外用原来的 target_step=65536、batch_size=8192 做了一轮：16 个采样环境、2 个评估环境、评估 20 局，耗时 **68.17 秒**，完成 **65536 transitions**，约 **961 transitions/秒**。这仍是一轮测速，长期训练吞吐和收敛性需要继续观察，不能把短测倍数等同于所有长训任务的加速倍数。

## 纯环境并发复测

每个并发数运行 256 个向量步、预热 8 步、重复两次，表内取中位数。此处是环境步/秒，不是机器人 transition/秒，也不包含策略网络推理或更新。

| 配置 | 并发环境数 | 环境步/秒 |
| --- | ---: | ---: |
| baseline-default | 10 | 84 |
| baseline-single | 8 | 327 |
| baseline-single | 10 | 389 |
| baseline-single | 16 | 418 |
| baseline-single | 24 | 441 |
| optimized-single | 8 | 679 |
| optimized-single | 10 | 804 |
| optimized-single | 16 | 914 |
| optimized-single | 24 | 1077 |

初筛还测过 4 个环境；较小并发没有表现出更高吞吐。初筛和 cProfile 的带仪器时间不用于上面的正式对比。

## 实现

- A* 动态机器人障碍栅格：用 NumPy 网格与同样的四个叉积条件替代 Python 双重逐点循环，保留取整、边界及角点规则。
- 雷达：把同一机器人各个角度的独立 2×2 系统合并批量求解，继续使用原 determinant 判定、矩阵求逆、线段参数范围、正负射线与有序 argmin。
- 静态障碍数据使用浅层列表副本后追加动态边，不再递归 deepcopy；未修改原静态数据。
- 训练阶段耗时和预算改用 `perf_counter()`。测试时发现 WSL wall clock 跳变导致旧代码出现负耗时，首次那组无效的训练计时已排除。正式训练短测采用锚定 wall clock 的单调时钟，所有组统一处理。
- 增加可重复的纯环境基准脚本和单线程数学库启动包装器，不全局修改系统线程配置。

没有减少雷达线数、降低碰撞频率、修改奖励或更改对手决策。

## 正确性验证

80 组随机/边界角度、机器人死亡条件下，A* 障碍集合和每台机器人的雷达数组与原实现逐元素完全一致。对 8、10、16、24 个并发环境，原版与优化版两次复测的观测、奖励和终止序列哈希也完全一致。已有 PPO/LSTM、对手测试与新增几何测试均通过，见 tests.log。

## 使用

在应用本分支提交的 Linux 项目目录中，激活原虚拟环境：

```bash
source .venv/bin/activate
bash scripts/with_single_thread_blas.sh train \
  --opponent mixed --steps 100000000 --target-step 65536 --batch-size 8192 \
  --num-envs 16 --eval-envs 2 --eval-episodes 20 --eval-gap 180 --threads 2 \
  --max-minutes 60 --run-name lstm-fast-1h
```

此处显式指定超参数；`--preset original` 会固定回 10 个环境，不适用于此次并发配置。包装器只影响本次进程及其子进程。

复测纯环境：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/benchmark_environment.py --envs 16 --steps 256 --output reproduction_runs/env-bench.json
```

原始逐次数据在 verified-results.json，完整训练短测在 training-throughput.json。此前时钟异常的旧训练日志只供排查，不作性能结论。
