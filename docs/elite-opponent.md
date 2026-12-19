# Elite v5 自对战复盘

`elite` 及 `mixed-elite` 中的 Elite 使用 [v5](../robomaster2D/robomaster2D/envs/src/agents/elite_enemy.py)。`elite-v4` 保留[上一版](elite-v4.md)。新版本改变横移时机和期望距离，沿用 v4 的选敌、射击补偿与过热处理。

## 独自接敌时损失偏高

[24 局 v4 镜像赛](results/elite-v4-self.json)采用种子 10101–10124，红方 13 胜、蓝方 11 胜。只统计每步开始时四车均存活的阶段，包含首车阵亡当步。单车有几何威胁而队友没有时记为独自接敌，沿用 v4 的 335 厘米和高障碍判定。这不能直接表示队友能否支援，也不能确定伤害来自哪台车。

胜方独自接敌 439 个机器人步，损失 2080 HP，平均每步 4.74 HP。败方 425 步损失 2640 HP，平均每步 6.21 HP。两组暴露时间接近，值得测试能否降低暴露期间的损失。

## 方案选择

在 10101–10112 换边赛里，优先派队友支援的候选 10 胜 13 负 1 平。尝试在进入近距离前横移，得到 17 胜 7 负，其中 1 局超时。继续在 10113–10124 换边，仍为 17 胜 7 负。

v5 在目标距离小于 430 厘米、无遮挡且未执行脱困时，沿目标切线横移，并按距离差调整靠近或后退速度，目标距离为 350 厘米。按当前速度外推三步并向侧方偏移 45 厘米，若预估位置与墙、障碍或机器人冲突，就反向绕行。最后复用三步避障评分，关闭原有的近距离偏好。这个分支也覆盖原先的受压撤退机动。视线受阻、更远或脱困时仍走旧逻辑。没有调整引擎射程或伤害。

## 冻结策略后的验证

[50 个新种子换边](results/elite-v5-final.json)共 100 局，v5 **74 胜 26 负**，红方 38 胜，蓝方 36 胜。26 个种子双胜、22 个各胜一局、2 个双负，无超时。对净胜负非零的 28 个种子做双侧精确符号检验，p 约 0.000003。

首车阵亡前，v5 独自接敌 1542 步损失 7420 HP，v4 为 1642 步损失 12600 HP，平均每步分别为 4.81 和 7.67 HP。v5 在全场累计 1876 个脱困步，v4 为 1193 个，后续可复查边角停滞与主动定点是否混淆。

同一历史前馈 PPO 权重、确定性 CPU 推理、完整比赛、每局清控制器，种子 2001–2100。Elite 从 [v4 的 77 胜](results/elite-v4-clean-2001-2100.json)到 [v5 的 78 胜](results/elite-v5-clean-2001-2100.json)，17 局由负转胜，16 局由胜转负。超时从 2 局增至 3 局，v5 超时种子为 2052、2058、2097。对 PPO 的提升没有明确证据。

## 复现

下列命令在已安装依赖的 Linux 仓库根目录执行。规则对战记录的 win 按红方取 1、0、-1，分别代表胜、平、负。PPO 记录中红方为 PPO。isolated 和 isolated_loss 记录首车阵亡前的独自接敌步数及同期掉血，slow 和 slow_loss 记录该阶段单步位移小于 5 厘米的步数和掉血。

```bash
python scripts/profile_elite.py --baseline v4 --mirror --seed 10101 --count 24 --output reproduction_runs/v4-self.json
python scripts/profile_elite.py --baseline v4 --seed 11101 --count 50 --output reproduction_runs/v5-final.json
python scripts/reproduce.py evaluate --opponent elite --device cpu --seed 2001 --episodes 100 --episode-steps 0 --reset-mode clean --output reproduction_runs/ppo-v5.json
```
