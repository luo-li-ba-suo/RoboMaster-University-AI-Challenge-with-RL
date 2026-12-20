# Elite v9 变向瞄准

`elite` 和 `mixed-elite` 中的 Elite 使用 [v9](../robomaster2D/robomaster2D/envs/src/agents/elite_enemy.py)。`--opponent elite-v8` 保留[上一版](elite-v8.md)。

## 为什么拿到首杀还会输

[24 局 v8 镜像赛](results/elite-v8-self.json)使用 19101–19124，红方 11 胜、蓝方 13 胜。先减员的一方有 18 局扳成 1v1，其中 16 局最终翻盘。首车阵亡前，两组各有 3364 个机器人步，最终胜方损失 5300 HP，败方损失 4900 HP。领先方两车仍按匀速瞄准，孤车却已经开始补偿目标变向。

重放 19104，第 27 步红方 1 号车阵亡，场上红方 0 号车有 200 HP，蓝方两车还有 200 和 140 HP。第 30–37 步两辆蓝车都选中了 0 号车并发出开火指令。0 号车纵坐标先从约 289 降到 284，再升至 324 厘米。它用 18 步打掉蓝方 3 号车，仅损失 40 HP，最终获胜。选敌与开火指令无法单独证明命中。

## 怎么决定提前量

1. 每队每步记录一次各敌车中心，最多保留 13 个位置。两辆车共用记录，重置时清空。经历 1v2 的孤车沿用 v8 逻辑直到终局。
2. 对其余情况，少于 9 个位置时保留匀速预测。样本足够时，分别对 X、Y 轴回看最近 4–8 个已经走完的三步区间。对比两种预测与真实位移的绝对误差。匀速模型使用区间开始时的速度 v。变向模型在该轴速度绝对值大于 7 时取零，其余情况取 v + 1.8a，a 为相邻两步速度之差。
3. 评分时，两种速度都乘以 2.6。这是沿用约 350 厘米交战距离下的提前量系数。变向模型少错超过 6 厘米记一票，多错超过 6 厘米扣一票。某轴净获至少 4 票才在该轴改用变向预测，无需连续获票。每步重新判断。
4. 发射时仍按实际距离计算飞行步数，保留原有己车运动补偿、角度限制、热量限制与 400 厘米停火规则。选敌、走位、伤害和胜负判定均未修改。速度骤变后可能要等几个样本才能切换，近距离交战的实际飞行时间也可能短于回看的三步。

## 开发对照

开发赛使用 19101–19124，各换边一次。下表从候选方记胜 / 负 / 平。固定 PPO 回归集参与了方案比较。

| 瞄准方案 | 对 v8（48 局） | 对历史 PPO（100 局） |
| --- | ---: | ---: |
| 仅在 2v1 领先时改用变向预测 | 30 / 17 / 1 | 未测 |
| 从开局就用变向预测 | 47 / 1 / 0 | 82 / 16 / 2 |
| 某轴最近出现一次换向就切换 | 43 / 4 / 1 | 81 / 17 / 2 |
| 某轴最近至少两次换向才切换 | 42 / 6 / 0 | 83 / 17 / 0 |
| 按已完成的预测误差切换 | 45 / 3 / 0 | 92 / 8 / 0 |

[开发逐局记分](results/elite-v9-development.json)按表中顺序使用 `guard`、`all`、`adapt`、`swing`、`learn`，`side` 是候选所在方，`result` 是候选视角的胜负。额外用 19101–19112 换边对战横移方式不同的 [v6](results/elite-v9-v6.json)，最终版本取得 19 胜 5 负。这组只作开发补充。

## 冻结后的换边验收

[种子 20101–20150](results/elite-v9-final.json)各换边一次。v9 **79 胜 21 负**，红方 44 胜 6 负，蓝方 35 胜 15 负。31 个种子双胜、17 个各赢一局、2 个双负。剔除净胜为零的种子后，按种子做双侧精确符号检验，p ≈ 1.31 × 10⁻⁷。20141 中 v9 执蓝的一局达到时间上限，按模拟器裁定记负。

- v9 先击毁对方一车的 69 局中赢了 59 局，先减员的 29 局中赢了 18 局。另有两局同一步各损失一车，v9 均获胜。两版从开局就可能走出不同轨迹，不能把这 29 局与 v8 的相同残局实验直接比较。
- 首车阵亡前，双方各 11528 个机器人步。v9 发弹 5685 发、掉血 19880 HP，v8 发弹 5772 发、掉血 26700 HP。不能从这个统计直接计算命中率。
- v9 低速时损失更多。每步位移不足 5 厘米时，v9 共 1754 步、损失 6180 HP，v8 共 1782 步、损失 4500 HP。同期脱困期间的累计损失为 3180 和 2500 HP。低速和脱困可能重叠，后续需逐步检查。

## 历史 PPO 复测

同一份前馈 PPO 在红方，使用 CPU 确定性 argmax、每局清空控制器，完整比赛上限 180 秒。

- **固定回归集 2001–2100。** [v8](results/elite-v8-clean-2001-2100.json) 84 胜 14 负 2 平，[v9](results/elite-v9-clean-2001-2100.json) 92 胜 8 负。8 负变胜、2 平变胜、2 胜变负。v9 无超时。该组参与了候选比较。
- **另取 20501–20532。** [新种子逐局对照](results/elite-v9-ppo-check.json)中，v8 取得 23 胜 9 负，v9 取得 26 胜 6 负。6 负变胜、3 胜变负。两版均无超时。只有 9 局胜负不同，这组结果尚不足以确定提升幅度。

## 复现

在已安装依赖的仓库根目录运行。将 `CKPT` 设为 2023 年前馈权重实际路径。

```bash
CKPT=scripts/results/models/2023-01-04_10-22-01/actor_best.pth
python scripts/profile_elite.py --baseline v8 --mirror --seed 19101 --count 24 --output reproduction_runs/v8-self.json
python scripts/profile_elite.py --baseline v8 --seed 20101 --count 50 --output reproduction_runs/v9-final.json
python scripts/reproduce.py evaluate --checkpoint "$CKPT" --opponent elite --device cpu --seed 2001 --episodes 100 --episode-steps 0 --reset-mode clean --output reproduction_runs/ppo-v9.json
for bot in elite-v8 elite; do
  python scripts/reproduce.py evaluate --checkpoint "$CKPT" --opponent "$bot" --device cpu --seed 20501 --episodes 32 --episode-steps 0 --reset-mode clean --output "reproduction_runs/ppo-check-$bot.json"
done
python -m unittest discover -s tests
```

[规则赛脚本](../scripts/profile_elite.py)的 `win` 从红方记分，1 胜、0 平、−1 负。跨版本补充赛调用其中的 `match(seed, red, blue)`，两方模块名分别为 `elite_enemy` 和 `elite_v6_enemy`，交换一次。新版从首车阵亡前就可能改变走向，不适用要求相同残局入口的 v8 配对脚本。PPO 评估文件按红方 PPO 记分，`losses` 为蓝方 Elite 获胜局数。实际并行评估逐种子新建环境，按种子排序汇总。控制器版本和权重 SHA-256 见评估文件。
