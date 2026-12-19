# Elite v4 自对战复盘

[当前策略](../robomaster2D/robomaster2D/envs/src/agents/elite_enemy.py)使用 `elite` 或 `mixed-elite`。旧版用 `elite-v3`，见 [v3 战术](elite-v3.md)。

## 首车阵亡前发生了什么

[24 局 v3 镜像赛](results/elite-v3-self.json)使用种子 6101–6124。为避免减员造成暴露时间偏差，只统计四车都存活时开始的决策步，包括首车阵亡的那一步。

| 指标 | 胜方 | 败方 |
|---|---:|---:|
| 机器人步数 | 2416 | 2416 |
| 同时暴露在两条射线下 | 627 | 636 |
| 发弹量 | 1340 | 1302 |
| 损失 HP | 4000 | 5660 |

败方发弹量仅少 38 发，却多掉了 1660 HP。几何暴露和发弹量都无法单独解释差距。检查引擎可见，它先瞄准，再移动，最后发弹。v3 仅外推目标位置，忽略了射手从瞄准到发射之间的位移，而且在过热不能发弹时依旧执行提前量转向。

## 射击修正

沿用 v3 选敌、绕行与避障。使用上一步位移、本步动作和加减速上限估计发射点，扣除射手的一步移动。按相邻观测估计目标速度，飞行步数减 0.4 步以缓和匀速外推，底盘修正限制在正负 9 度。已锁定指定目标时，如底盘与目标方向差超过 22 度则暂缓发射。过热时沿用原始朝向指令。预测没有模拟碰撞和敌方突然变向。

开发时仅补偿位移等射击几何改动在 7101–7140 换边赛中为 42 胜 38 负。加入冷却处理、停火阈值和外推折扣后，6101–6124 换边赛为 29 胜 19 负。这些数据用于选方案。

## 独立换边赛

[8101–8150 共 100 局](results/elite-v4-final.json)，v4 红方 28 胜、蓝方 24 胜，共 52 胜 48 负。10 个种子双胜、32 个各胜一局、8 个双负，尚无稳定压制 v3 的证据。

首车阵亡前，v4 发弹 4113 发，对方损失 18220 HP。v3 发弹 4549 发，对方损失 17700 HP。按对方损失除以发弹量估算，分别为 4.43 和 3.89 HP/发。这个比值包含尚未命中的在途弹和其他伤害，不能当作命中率。

记录中 win 为红胜 1、蓝胜 -1、平 0。first 记录从零开始的首次阵亡步和同一步阵亡车号。opening、exposed、shots、opening_loss 分别统计首车阵亡前的机器人步、双线暴露步、发弹量和 HP 损失。turning 和 turn_loss 统计单步底盘转角超过 6 度的步数及同期损失。

## 历史 PPO 对照

同一历史前馈权重、确定性 CPU 推理、清理控制器、完整比赛，种子 2001–2100 分 20 批各 5 局。[对 v3](results/elite-v3-clean-2001-2100.json) 的 PPO 为 31 胜 68 负 1 平，[对 v4](results/elite-v4-clean-2001-2100.json) 为 23 胜 77 负。22 局由胜变负、13 局由负变胜、1 局由平变胜。本批数据支持继续测试，不能保证其他种子和模型有同样提升。

```bash
python scripts/profile_elite.py --baseline v3 --mirror --seed 6101 --count 24 --output reproduction_runs/v3-self.json
python scripts/profile_elite.py --baseline v3 --seed 8101 --count 50 --output reproduction_runs/v4-final.json
python scripts/reproduce.py evaluate --opponent elite --device cpu --seed 2001 --episodes 100 --episode-steps 0 --reset-mode clean --output reproduction_runs/ppo-v4.json
```
