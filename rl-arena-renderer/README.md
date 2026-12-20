# RL ARENA · 3D 回放器样片

本阶段是基线回放采集器和一个独立三维镜头。默认镜头选自 PPO 的 30003 号场景，进攻型脚本对手，双方均为原始 2v2 对局中的一台焦点车。第 44 至 69 步之间的约 1.25 秒仿真按 0.25 倍播放。视频为无声 H.264，1080 × 1440，60 fps，共 300 帧。时间读数为原始对局时间，底部细线为片段进度。

## 体验

![PPO 对阵进攻型对手的交火片段](preview.png)

仓库内附 PPO 和 GRPO 各两场回放。默认播放 PPO 的 30003 号镜头。进入 `rl-arena-renderer` 目录执行下方前三条命令，再用支持 WebGL 2 的浏览器打开 `../outputs/rl-arena/renderer/arena-3d.html`。点击画面、空格或回车可暂停和继续。生成的 HTML 包含 Three.js 和这场比赛的数据，离线可用。直接打开源目录的 view.html 会受到浏览器本地模块限制。

## 重新导出

在 Windows 上使用 Node.js 24。最后两条导出命令还需要 Microsoft Edge。此版本用本机 Edge 的无头模式输出，内置场地纹理来自程序绘制。预览文件、关键帧和视频写入相邻的 `../outputs/rl-arena/renderer/`，重新运行会替换同名导出文件。

```powershell
npm.cmd ci --ignore-scripts
npm.cmd test
npm.cmd run bundle
node export.mjs --stills
node export.mjs
```

## 数据与校验

使用附带的四份 JSON 即可测试、回放和导出。`capture.py` 是可选的采集脚本，依赖本分支未附带的 `scripts.compare_ppo_grpo`、`elegantrl_dq.train.benchmark`、一小时基线权重和原评估文件。若已有这些依赖，在基线实验的 Linux 仓库根目录运行以下命令。将 WORKSPACE 设为包含渲染器和评估输出的目录。

```sh
PYTHONPATH="$PWD" .venv/bin/python "$WORKSPACE/rl-arena-renderer/capture.py" --bench "$WORKSPACE/outputs/ppo-grpo-benchmark"
```

每局用 CPU 确定性动作执行一次原始评估和一次带记录的评估，核对两次结果与原 comparison.json。包括初始签名、结束步数、胜负平与平均奖励。记录钩子仅存在于单独的评估子进程。每局 frames[0] 为开局，之后逐步记录机器人位置、底盘角、云台相对角、血量与目标。shots 以 start 为初始下标，path 从发射位置到末段，每条弹丸的结束步为 start + path.length − 1。命中机器人分为装甲面和非装甲部分，后者不显示装甲命中特效。range、wall、boundary、cut 分别代表射程、掩体、出界和回放截止。

测试覆盖 291 次决策、455 次发射、231 次机器人接触，其中 46 次发生在发射当帧。66 次单车血量下降均有同帧装甲接触事件。命中数和扣血次数不等，具体结算由原裁判决定。

## 视觉范围

- 轮子滚动按位移和底盘旋转推算。高度、光照、材质、颜色与火花为展示设计。云台、底盘和血量从记录读取。命中时间使用仿真步，亮点取对应装甲面中心，非精密弹道交点。
- 三维渲染从 20 Hz 位置和角度插值。血量在对应帧变化，运动与特效可逐帧复现。
- 当前样片构图与血条位置为 30003 号双车交火段专门安排。模型和时间轴可复用。自动双屏跟随、通用剪辑器和完整比赛导出暂未实现。
