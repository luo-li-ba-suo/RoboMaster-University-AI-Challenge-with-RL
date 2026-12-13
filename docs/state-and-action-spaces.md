# 状态空间与动作空间

本文按当前代码说明默认 **2v2、红方为 `rl_trainer`、蓝方为规则对手** 时，策略实际接收的观测和输出的动作。进攻型、撤退型和 elite 对手均适用。索引从 **0** 开始，切片采用 Python 的左闭右开约定。

## 1. 默认接口概览

| 项目 | 默认值 / 形状 | 含义 |
| --- | --- | --- |
| 机器人总数 | 4 | 红方 ID 0、1；蓝方 ID 2、3 |
| 每台学习机器人的向量观测 | `float32[74]` | 自身、队友、敌方状态及相对几何信息 |
| 每台学习机器人的雷达观测 | `float32[6, 30]` | 30 个方向的最近交点距离及类别 |
| 每台学习机器人的动作 | `MultiDiscrete([3, 3, 3, 2, 2])` | 平移 X、平移 Y、底盘旋转、射击、目标选择 |
| 单台机器人动作组合数 | `3×3×3×2×2 = 108` | 五个动作分量的笛卡尔积 |
| 决策时间间隔 | 0.05 秒仿真时间 | 默认每步一帧、每秒 20 帧 |
| 训练回合默认长度 | 最多 128 步 | 约 6.4 秒；与观测维度无关 |

默认配置为 `use_lidar=True`、`lidar_num=30`、`use_obstacle_map=False`、`buff_mode=False`。当前 PPO 入口不叠历史帧或历史动作，因此单台机器人的网络输入保留 `(74,)` 和 `(6, 30)` 两部分。LSTM 隐状态由策略维护，不附加在环境的 74 维向量里。

## 2. 环境实际返回什么

```python
observations, info = env.reset()

# 列表位置对应全局机器人 ID，不是只包含存活学习机器人的紧凑列表。
observations = [
    [vector_0, lidar_0],   # 红方机器人 0
    [vector_1, lidar_1],   # 红方机器人 1
    None,                 # 规则对手由自身控制，不向策略返回观测
    None,
]

# vector_0.shape == (74,)
# lidar_0.shape == (6, 30)
# info 中的 trainers_ / testers_ 给出当前受神经网络控制的机器人 ID。
```

`env.step(actions)` 返回 `(observations, rewards, done, info)`。奖励按本步参与训练的机器人顺序返回，不能直接把它当成固定四维奖励向量。`VecEnvironments` 包装后最外层再增加环境维，并会在回合结束时自动 reset；详细语义以该包装器为准。

Gym 声明的 `observation_space` 只描述单台机器人的向量部分；真实返回值还包含机器人列表和雷达矩阵，**不能把 `(74,)` 的 Box 当成整个 reset/step 返回值的结构**。

## 3. 74 维向量的布局

单台红方机器人的字段顺序是：自身 → 队友 → 敌方 0 → 敌方 1 → 相对几何。

| 切片 | 维度 | 内容 |
| --- | ---: | --- |
| `vector[0:25]` | 25 | 自身：6 项基础状态 + 19 项本步事件 |
| `vector[25:50]` | 25 | 队友：同上 |
| `vector[50:56]` | 6 | 敌方 0 的基础状态；红方视角对应全局 ID 2 |
| `vector[56:62]` | 6 | 敌方 1 的基础状态；红方视角对应全局 ID 3 |
| `vector[62:66]` | 4 | 自身到队友的相对几何 |
| `vector[66:70]` | 4 | 自身到敌方 0 的相对几何 |
| `vector[70:74]` | 4 | 自身到敌方 1 的相对几何 |

合计：`25 + 25 + 6 + 6 + 4×3 = 74`。机器人 1 的自身和队友块会交换身份，仍保持“自己在前、队友在后”；敌方仍按其 enemy 列表顺序排列。

### 3.1 六项基础状态

以下偏移适用于每个机器人的基础状态块。例如自身 x 在索引 0，队友 x 在索引 25，敌方 0 的 x 在索引 50。

| 块内偏移 | 字段 | 实际写入观测的数值 |
| --- | --- | --- |
| 0 | `x` | `robot.x / 808` |
| 1 | `y` | `robot.y / 448` |
| 2 | `hp` | `robot.hp / 100` |
| 3 | `angle` | `robot.angle / 180` |
| 4 | `vx` | `robot.vx / 10` |
| 5 | `vy` | `robot.vy / 10` |

地图原点在左上，X 向右、Y 向下。底盘角度 0° 朝向 +X，+90° 朝向 +Y。`vx/vy` 读取模拟器保存的 Robot 字段，不是在观测层通过位置差分计算。

**归一化后的值不保证都在 `[0, 1]`。** 默认初始血量为 200，因此初始 hp 特征为 **2.0**；角度、速度和部分相对量可以为负。代码直接除以上界，没有在这里执行裁剪或标准化。Gym Box 中的 bounds 沿用了原始字段范围，也不能作为实际归一化数值范围的精确说明。

### 3.2 学习方额外的 19 项本步事件

下面是自身 25 维块的完整事件顺序。队友块采用相同顺序，每个索引再加 25。所有事件均读取 `.one_step`，当前归一化除数为 1，因此保留其原记录值；不要统一假设为布尔值。

| 自身索引 | 字段 | 含义 |
| --- | --- | --- |
| 6 | `enemy_hit_record.left.one_step` | 击中敌方左侧装甲的记录 |
| 7 | `enemy_hit_record.right.one_step` | 击中敌方右侧装甲的记录 |
| 8 | `enemy_hit_record.behind.one_step` | 击中敌方后装甲的记录 |
| 9 | `enemy_hit_record.front.one_step` | 击中敌方前装甲的记录 |
| 10 | `armor_hit_enemy_record.left.one_step` | 自身左侧装甲被敌方击中的记录 |
| 11 | `armor_hit_enemy_record.right.one_step` | 自身右侧装甲被敌方击中的记录 |
| 12 | `armor_hit_enemy_record.behind.one_step` | 自身后装甲被敌方击中的记录 |
| 13 | `armor_hit_enemy_record.front.one_step` | 自身前装甲被敌方击中的记录 |
| 14 | `wheel_hit_obstacle_record.one_step` | 轮部与障碍物碰撞 |
| 15 | `wheel_hit_wall_record.one_step` | 轮部与场地边界碰撞 |
| 16 | `wheel_hit_robot_record.one_step` | 轮部与其他机器人碰撞 |
| 17 | `armor_hit_obstacle_record.left.one_step` | 左侧装甲与障碍物碰撞 |
| 18 | `armor_hit_obstacle_record.right.one_step` | 右侧装甲与障碍物碰撞 |
| 19 | `armor_hit_obstacle_record.behind.one_step` | 后装甲与障碍物碰撞 |
| 20 | `armor_hit_obstacle_record.front.one_step` | 前装甲与障碍物碰撞 |
| 21 | `armor_hit_robot_record.left.one_step` | 左侧装甲与机器人碰撞 |
| 22 | `armor_hit_robot_record.right.one_step` | 右侧装甲与机器人碰撞 |
| 23 | `armor_hit_robot_record.behind.one_step` | 后装甲与机器人碰撞 |
| 24 | `armor_hit_robot_record.front.one_step` | 前装甲与机器人碰撞 |

这里敌方规则控制器继承基础六项状态，因此没有把敌方相同的 19 项事件一并加入向量。维度由实际控制器声明的字段决定，不能脱离机器人数量、控制器类型和配置永久写死为 74。

### 3.3 四项相对几何

每个目标的四项内容，按下表顺序连续排列：

| 相对块内偏移 | 内容 | 计算方式 |
| --- | --- | --- |
| 0 | 中心距离 | `distance(self, target) / 924` |
| 1 | X 相对量 | `(self.x - target.x) / 808` |
| 2 | Y 相对量 | `(self.y - target.y) / 448` |
| 3 | 相对方位角 | `wrap(bearing(self → target) - self.angle) / 180` |

X/Y 相对量使用“自身减目标”的符号；角度使用“自身指向目标”的方向，再减底盘朝向。两者不能直接按同一个向量方向理解。

敌方基础状态和相对几何直接从模拟器读取，这部分没有按 `camera_vision` 遮挡裁剪。它并非只提供摄像头当前可见的敌方坐标；同时，它也没有包含模拟器全部内部状态。

### 3.4 阵亡与缺失值

刚被击杀的本步仍可提供终止观测并结算奖励；后续无效机器人的基础状态和对应相对几何置零。学习机器人移出 trainers/testers 后，外层列表对应位置变为 `None`。因此应结合 info 中的 ID 列表处理存活机器人，不能仅凭全零向量判断。

## 4. 雷达矩阵 `(6, 30)`

30 个方向覆盖一圈，相邻方向相差 **12°**。角度按地图全局坐标生成：第 0 列沿 +X，第 15 列沿 −X；不是以机器人头朝向为第 0 列。

| 通道 | 内容 |
| ---: | --- |
| 0 | 该方向最近交点距离，除以 808 |
| 1 | 最近交点属于高障碍或场地边界时为 1 |
| 2 | 最近交点属于低障碍时为 1 |
| 3 | 最近交点属于队友时为 1 |
| 4 | 最近交点属于敌方 0 时为 1 |
| 5 | 最近交点属于敌方 1 时为 1 |

通道 1–5 对最近交点进行类别标记；被前方物体挡住的更远物体不会再作为该列的另一个交点输出。阵亡机器人在此按高障碍处理。距离除数是场地长度 808，不是每条射线各自的最大长度，不应假定通道 0 始终不超过 1。

## 5. 多离散动作

策略为**每台机器人**输出一个五元素整数数组：

```python
action = [move_x, move_y, rotate, shoot, shoot_target]
```

| 索引 | 分量 | 网络输出的合法取值 | 解码后 |
| --- | --- | --- | --- |
| 0 | X 平移 | `0 / 1 / 2` | `−1 / 0 / +1` 的 X 加速控制 |
| 1 | Y 平移 | `0 / 1 / 2` | `−1 / 0 / +1` 的 Y 加速控制 |
| 2 | 底盘旋转 | `0 / 1 / 2` | `−1 / 0 / +1` 的角加速控制 |
| 3 | 射击 | `0 / 1` | 不请求射击 / 请求射击 |
| 4 | 目标 | `0 / 1` | 选择本机敌方列表中的第 0 / 1 台 |

前三项解码时减 1；射击和目标选择不偏移。默认按地图坐标轴平移：正 X 向右、正 Y 向下。动作控制加速度和角加速度，由引擎进一步处理惯性、阻力、限速和碰撞，因此 `move_x=1` 表示解码为零控制，并不保证该帧已经停止移动。

对于红方机器人，目标 0/1 对应全局 ID 2/3；对于蓝方神经网络机器人，目标 0/1 对应 ID 0/1。底层在所选目标阵亡或不可见时，可能换成另一台存活且可见的目标。因此应区分“策略请求目标”和“引擎最终瞄准目标”。

### 5.1 自动瞄准与射击条件

策略不直接输出炮塔 yaw。底层控制器根据目标自动选择装甲位置、转动云台，并更新 `aimed_enemy`。`rl_trainer` 解码动作时，只有 `aimed_enemy is not None` 才会把射击请求传给控制器；实际发射仍受存活、弹药、过热、冻结状态和比赛规则等限制。

所以 `shoot=1` 表示请求射击，不表示这一帧必然生成一颗子弹。

### 5.2 给整个环境发送动作

```python
import numpy as np

actions = [
    np.array([1, 1, 1, 1, 0], dtype=np.int64),
    np.array([2, 1, 1, 1, 1], dtype=np.int64),
    None,
    None,
]

# 机器人 0：零平移/旋转控制，请求向敌方 0 射击。
# 机器人 1：沿地图 +X 加速，请求向敌方 1 射击。
# 蓝方为规则对手，其动作由自身控制器产生。
observations, rewards, done, info = env.step(actions)
```

网络有 5 个分类输出头，logits 总长度为 `3+3+3+2+2 = 13`；这与 108 个完整组合动作不是同一维度。当前网络按分量采样或 argmax，再组合成五元素动作。

## 6. 配置变化时如何理解维度

- 开启 buff：向量前部增加时间及 buff 状态，后续索引整体后移；本文的 74 维索引表不再直接适用。
- 切换局部地图：输入可改为局部障碍地图，默认大小参数为 100；需要重新核对实际返回值、shape 和网络参数。雷达与局部地图应选择一致的配置，避免同时开启后 metadata 与实际返回分支不一致。
- 机器人数量或控制器字段变化：重新计算向量和动作维度。当前控制器、目标选择和雷达实现中含有 2v2 约定，不能仅修改数量就假定支持任意规模。
- 启用帧堆叠或历史动作：`VecEnvironments.init()` 会扩展网络输入，需以包装后的 `state_dim` 和 `observation_matrix_shape` 为准。
- 切换 `Discrete` 或 `Hybrid`：属于其他编码分支，不能把上面的五元素 MultiDiscrete 示例直接套用。

默认向量没有直接列入剩余时间、弹药、热量或飞行子弹列表；不要把这些模拟器字段默认当成网络已有输入。时间在上述默认 `buff_mode=False` 配置下未进入向量。

## 7. 源码入口

- [观测拼接、空间声明与环境接口](../robomaster2D/robomaster2D/envs/RMUA_Env_for_RL.py)：`init_obs_space`、`get_individual_observation`、`get_observations`、`decode_actions`。
- [基础状态与动作定义](../robomaster2D/robomaster2D/envs/src/agents_base.py)：`Base_Agent`。
- [学习方事件字段与动作偏移](../robomaster2D/robomaster2D/envs/src/agents/rl_trainer.py)：`My_Agent`。
- [雷达距离和类别](../robomaster2D/robomaster2D/envs/kernel_map.py)：`update_lidar_array`、`get_obstacle_channel`。
- [相对坐标和方位角](../robomaster2D/robomaster2D/envs/kernel_game.py)：`run_camera_lidar`。
- [运动、自瞄和目标替换](../robomaster2D/robomaster2D/envs/kernel_engine.py)：`orders_to_acts`、`get_valid_target_index`、`auto_aim`。
- [默认配置](../robomaster2D/robomaster2D/envs/options.py)与[训练包装器](../elegantrl_dq/envs/env.py)。
