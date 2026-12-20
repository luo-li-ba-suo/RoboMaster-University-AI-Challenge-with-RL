# 项目文档

| 文档 | 内容 |
| --- | --- |
| [环境与结果复现](reproduction.md) | WSL2 / RTX 5080 安装依赖、比赛长度、历史模型、LSTM 修复与 GPU 训练验证 |
| [对手升级与观战](opponents.md) | 对手选择、训练入口、原生实时观战和 100 局对照 |
| [Elite v10 机动与预判](elite-opponent.md) | 变速横移、反向预测和跨版本验收 |
| [Elite v9 变向瞄准](elite-v9.md) | 对比近期预测误差、换边赛与 PPO 复测 |
| [Elite v8 单车残局](elite-v8.md) | 1v2 选敌、变向瞄准与相同残局对照 |
| [Elite v7 双车协同](elite-v7.md) | 双车选敌、掩护走位与两组百局验收 |
| [Elite v6 自对战复盘](elite-v6.md) | 脱困误判、换目标及换边验证 |
| [Elite v5 自对战复盘](elite-v5.md) | 横移距离、独自接敌与新种子验证 |
| [Elite v4 自对战复盘](elite-v4.md) | 射击修正、换边验证与历史 PPO 对照 |
| [Elite v3 自对战复盘](elite-v3.md) | 双线暴露、移动提前量和 80 局换边验证 |
| [Elite v2 验收](elite-v2-validation.md) | 新旧同协议100局对照、直接对战与训练验证 |
| [Elite v1 历史流程](elite-v1.md) | 旧版集火评分、A*和局部运动参数 |
| [Elite 失败复盘](elite-failure-analysis.md) | 原评估失败分类、逐步重放证据、跨局状态限制与改进优先级 |

运行命令均从仓库根目录执行。评估、训练和观战入口为 [scripts/reproduce.py](../scripts/reproduce.py)。

## 结果数据

`results/` 保存小体积的逐局 JSON、训练摘要、环境版本及回归证据。动画、模型副本和完整逐步轨迹由命令生成，不纳入文档目录。

- [原对手，默认 128 步](results/pretrained-handcrafted-128.json)
- [原对手，完整比赛](results/pretrained-handcrafted-full-100.json)
- [Elite，完整比赛](results/pretrained-elite-full-100.json)
- [Elite 连续复盘摘要](results/elite-analysis.json)

历史评估保留了旧引擎的跨局控制器状态；新版评估默认使用clean协议，不能直接混合两种口径的结果。种子控制了随机数，但不能据此把各局视为完全独立初始化；单独重放某个后续种子可能不一致。详见失败复盘中的评估限制。
