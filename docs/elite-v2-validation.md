# Elite v2 升级与验收

完成日期：2026-12-13。保留 v1 对照，将 `elite` 升级为 v2，重点处理停滞、有效输出和受压机动。决策与参数见[新版流程](elite-v2.md)，历史失败证据见[v1失败复盘](elite-failure-analysis.md)。

## 正式对照

同一份历史 `actor_best.pth`、确定性策略、CPU推理、双方2台机器人、完整比赛、相同独立种子 **2001–2100**；两组均显式清理控制器状态。开发仅使用1001–1010，验收期间没有根据结果调节决策参数。

| 指标 | Elite v1 | Elite v2 |
| --- | --- | --- |
| 旧模型胜 / 负 / 平 | 73 / 27 / 0 | 58 / 42 / 0 |
| 旧模型胜率 | 73% | 58% |
| Elite自身胜率 | 27% | 42% |
| Elite胜率95% Wilson区间 | 19.3%–36.4% | 32.8%–51.8% |
| 时间上限对局数 | 6 | 1 |
| 平均 / 中位仿真步数 | 294.88 / 81.5 | 157.43 / 100.5 |

本批样本中，旧模型胜率下降15个百分点，Elite自身胜率由27%提高到42%。有28个种子从旧模型获胜变为Elite获胜，13个种子反向变化；双侧精确McNemar检验 p=0.0275。该结果支持本批条件下的增强，不能据此保证对所有模型或地图都更强。

这里v1的73%是新协议和新种子重新测得，数值恰好与旧连续测试相同；它没有沿用旧结果。新版仍有1场时间上限对局，不能说已经消除了全部停滞。

## 直接对战与训练

用种子3001–3010，每个种子交换一次红蓝位置，共20局：**v2胜18、v1胜2、平0**。这是补充的小样本测试，采用相同原始规则和清理协议。

完成一次GPU PPO+LSTM训练链路验证：2048个机器人transition、32次Actor更新，约67.8秒；模型已保存且参数有限。它验证接口和执行链路，不代表策略已收敛。12项回归测试通过，另验证了旧模式前两局重放及新版2001/2002对局一致性。

## 复现命令

在Linux完整检出中，从仓库根目录运行：

```bash
source .venv/bin/activate
python scripts/reproduce.py evaluate --opponent elite-v1 --reset-mode clean --seed 2001 --episodes 100 --episode-steps 0 --device cpu --output reproduction_runs/v1-clean.json
python scripts/reproduce.py evaluate --opponent elite-v2 --reset-mode clean --seed 2001 --episodes 100 --episode-steps 0 --device cpu --output reproduction_runs/v2-clean.json
python scripts/reproduce.py evaluate --watch --opponent elite-v2 --reset-mode clean --episode-steps 0 --episodes 100
python scripts/reproduce.py train --opponent elite-v2 --run-name my-elite-v2
python scripts/evaluate_elite_matchup.py --seed 3001 --episodes-per-side 10 --reset-mode clean --output reproduction_runs/v2-vs-v1.json
```

`mixed-elite` 在 v2 发布时混合原进攻、撤退和v2；v1单独保留为 `elite-v1`。复现历史连续评估须使用 `--reset-mode legacy`；历史Elite失败工具已固定使用v1及旧协议。

## 数据与版本记录

- [v1逐局结果](results/elite-v1-clean-2001-2100.json)、[v2逐局结果](results/elite-v2-clean-2001-2100.json)。
- [直接对战](results/elite-v2-head-to-head.json)、[训练摘要](results/elite-v2-training.json)、[汇总](results/elite-v2-summary.json)。
- [发布整理说明](results/elite-v2-release-note.json)保存评测时的源码哈希和发布版本哈希。验收后仅补正对手展示名、将相同的清理操作共享给环境和训练入口，未改变决策方法；已核对代表性对局的胜负、步数与终局HP一致。

本地使用独立源代码工作树，训练和结果放在WSL Linux文件系统；原GRPO实验工作区及master上的LSTM修复均未改动。

![新版验收对照](results/elite-v2-validation.png)
