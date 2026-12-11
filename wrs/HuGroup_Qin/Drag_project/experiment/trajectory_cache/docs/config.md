# `sample_config_bspline_near_infeasible.json` 配置说明

本文档说明 near-infeasible B-spline 轨迹采集配置中各字段的含义。配置文件路径：

`experiment/trajectory_cache/sample_config_bspline_near_infeasible.json`

运行示例：

```bash
cd .../Drag_project
python -m experiment.trajectory_cache \
  --config experiment/trajectory_cache/sample_config_bspline_near_infeasible.json \
  --job-index 0
```

顶层 `jobs` 数组中每个 job 会与顶层默认值 **递归合并**；job 内同名字段覆盖顶层。

---

## 1. `object` / `grasps` / `env`

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `object.mesh_path` | `bottle.stl` | 物体 mesh，用于 WRS 碰撞与可视化 |
| `grasps.pickle_path` | `bottle_grasp_57.pickle` | 该物体上预计算的 grasp 集合 |
| `env.env_module` / `env_class` | `nova2_gripper_v3` | 机器人仿真环境 |
| `env.robot_kwargs.enable_cc` | `true` | 开启碰撞检测 |

---

## 2. `sampling`（全局随机与 DP 参数）

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `seed` | `12` | 随机种子，保证可复现 |
| `xyrange` | `xmin,xmax,ymin,ymax,θmin,θmax` | 搜索 start/goal 时物体初始位姿的 SE(2) 采样范围（米 / 弧度） |
| `family_joints` | `"0,2,4"` | IK family 划分所用的关节索引；Full-DP / Soft-DP 在此 family 集合上切换 |
| `tau_joint` | `0.3` | 相邻 waypoint 关节角 L2 距离阈值；超过则 DP 认为不可连续（影响 regrasp / IK switch 判定） |

---

## 3. `benchmark`（采集主流程开关）

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `enabled` | `true` | 启用 B-spline ideal 采集模式（否则走旧 builder 路径） |
| `goal_distance_min` / `goal_distance_max` | `0.3` / `0.8` | start 与 goal 的加权 SE(2) 距离范围：`sqrt(dx^2 + dy^2 + (goal_theta_weight * dtheta)^2)` |
| `goal_dtheta_min` / `goal_dtheta_max` | `0.4` / `1.0` | start 与 goal 朝向差范围（弧度）；用于保证轨迹有明显旋转 |
| `goal_theta_weight` | `0.1` | theta 的米制权重（m/rad）；越大，同样距离预算下允许的旋转越小 |
| `store_q` | `true` | 是否把每个 grasp 在各 waypoint 的 IK 解 `Q` 写入 pkl（repair 实验需要） |
| `max_task_attempts` | `2000` | 单次 job 最多尝试多少次采样；两类配额都满或达到此上限后停止 |

---

## 4. `benchmark.bspline`（B-spline 轨迹生成）

### 4.1 基本形状

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `enabled` | `true` | 使用 B-spline 控制点采样 |
| `num_control_points` | `6` | 控制点总数（含固定端点 start / goal）。可以是单个整数（所有轨迹复杂度固定），也可以是整数列表，例如 `[2,3,4,5,6,7,8,9,10]`——每次采样都会从列表中随机抽取一个值，使数据集中混合不同复杂度的轨迹。控制点数为 `2`（即没有中间点，只有 start/goal）时退化为直线 / 线性插值，控制点越多、中间可扰动的自由度越大，轨迹形状越复杂。可以把 "复杂度" 理解为 `num_control_points - 2`（0 = 直线，8 = 10 个控制点，最复杂）。 |
| `num_control_points_weights` | 无（默认均匀采样） | 仅当 `num_control_points` 为列表时生效；与列表等长的权重数组，用于控制各复杂度档位被抽到的概率（会自动归一化）。 |
| `degree` | `3` | B-spline 阶数 |
| `num_waypoints` | `31` | 未启用 density resample 时的 waypoint 数；启用 resample 时仅作 fallback |

### 4.2 Start / Goal 策略

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `start_goal_mode` | `"fixed_feasible_pair"` | 先搜索 **Full-DP 完全可行** 的 start/goal pair，再固定端点只扰动中间控制点 |
| `num_fixed_pairs` | `4` | 预搜索几组不同的可行 pair，增加轨迹多样性 |
| `attempts_per_pair` | `100` | 每组 pair 连续尝试多少次后轮换到下一组（共享总 `max_task_attempts` 配额） |

可选字段（当前未配置）：

- `fixed_start_se2` / `fixed_goal_se2`：手动指定 `[x, y, θ]`，跳过自动搜索
- `fixed_pair_search_attempts`：搜索单组可行 pair 的最大尝试次数（默认 500）

### 4.3 扰动模式 `mode_probabilities` / `mode_configs`

每次采样按概率选一种模式，在中间控制点上施加扰动（端点始终固定）：

| 模式 | 概率 | 用途 |
|------|------|------|
| `mild` | 0.20 | 轻扰动，倾向产生 **可行** 轨迹 |
| `repairable_infeasible` | 0.40 | 轻扰动 + 多点 local bump，倾向产生 **局部不可行（易修）** 轨迹 |
| `heavily_infeasible` | 0.40 | 更强全局扰动 + 更多/更大 local bump，倾向产生 **难修** infeasible 轨迹 |

扰动在 start→goal 直线坐标系下分解：

| 参数 | `repairable_infeasible` 当前值 | `heavily_infeasible` 当前值 | 含义 |
|------|-------------------------------|------------------------------|------|
| `lateral_std` | `0.025` | `0.08` | 垂直于 start-goal 方向的 xy 高斯标准差（米） |
| `longitudinal_std` | `0.010` | `0.03` | 沿 start-goal 方向的 xy 标准差 |
| `theta_std` | `0.5` | `0.8` | 各中间控制点朝向扰动标准差（弧度） |
| `local_bump_prob` | `1.0` | `1.0` | 对选定中间控制点施加 bump 的概率 |
| `local_bump_xy_std` | `0.2` | `0.25` | bump 的 xy 幅度标准差 |
| `local_bump_theta_std` | `1.0` | `1.2` | bump 的 θ 幅度标准差 |
| `local_bump_count` | `3` | `5` | 施加 bump 的中间控制点个数 |

`heavily_infeasible` 可通过 `mode_filter_overrides.heavily_infeasible.geometry_filter` 放宽 `max_path_length`（当前 `1.8`）以允许更大变形通过几何过滤。

`mild` 未在 JSON 中 override 时使用 `control_point_sampler.py` 内置默认值（无 local bump）。

### 4.4 工作空间边界

| 字段 | 含义 |
|------|------|
| `control_point_bounds` | 采样/clip 控制点 xy 的范围 |
| `trajectory_bounds` | 重采样后整条轨迹 waypoint 必须在范围内，否则几何过滤拒绝 |

当前两者均为 `x∈[-0.65,0.65], y∈[0.10,1.00]`。

### 4.5 Waypoint 密度 `density_sweep`

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `enabled` | `true` | 按目标步长重采样 B-spline |
| `target_step_xy_values` | `[0.010]` | **只允许一个值**：相邻 waypoint 目标 xy 步长 ≈ 1 cm |
| `target_step_theta` | `0.05` | 相邻 waypoint 目标 theta 步长（弧度，可选）。设置后重采样按 **xy 与 theta 的联合弧长** 取点：`sqrt((step_xy/target_step_xy)^2 + (step_theta/target_step_theta)^2)`，theta 变化快的地方也会自动加密 waypoint，而不是只由 xy 弧长决定。省略或 `<=0` 时退回旧的纯 xy 弧长重采样。 |
| `dense_waypoints` | `300` | 重采样时先密采再抽稀，保证弧长均匀 |
| `min_waypoints` / `max_waypoints` | `20` / `80` | 重采样后 waypoint 数量上下限（xy/theta 联合弧长仍受此限制，theta 很陡时可能顶到 `max_waypoints`） |

> 注：多分辨率 sweep（多个 `target_step_xy` 轮换）已移除；列表里只能有一个值。

### 4.6 几何过滤 `geometry_filter`

在 WRS IK / Full-DP 之前丢弃明显不合理的轨迹。`target_step_xy` / `target_step_theta` 是**生成阶段**主动控制密度的目标值，`max_adjacent_*_step` 是**过滤阶段**的安全上限，用来兜底极端尖峰（如端点、clip 造成的局部突变），不应作为主要的密度控制手段：

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `max_adjacent_xy_step` | `0.04` | 相邻 waypoint 最大 xy 步长（米） |
| `max_adjacent_theta_step` | `0.15` | 相邻 waypoint 最大朝向变化（弧度） |
| `max_smoothness` | `15.0` | 二阶差分平滑度能量上限 |
| `min_boundary_margin` | `0.0` | 轨迹到 `trajectory_bounds` 边界的最小余量；0 表示贴边也可 |
| `max_path_length` | `1.40` | 路径总长度上限（米） |
| `min_path_length` | `0.06` | 路径总长度下限（米） |

### 4.7 参数敏感度复核结论

基于 [step_sensetive_test.py](wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/step_sensetive_test.py) 产出的 `data/step_sensitivity_bottle_57.report.json`（`tau_joint=0.3`）对上面两节的参数分三类复核：

**类别 1（直接量，查表）**：本身就是 SE(2) 步长，直接查敏感度曲线的 `P(joint-connected | IK-reachable)`：

| 参数 | 值 | 连通率（tau_joint=0.3） |
|------|-----|--------------------------|
| `target_step_xy` | 0.010 | 0.996 |
| `target_step_theta` | 0.05 | 0.997（插值） |
| `max_adjacent_xy_step` | 0.04 | 0.928 |
| `max_adjacent_theta_step` | 0.15 | 0.966 |

四者均在安全区（>0.9），生成目标值本身几乎不会破坏关节连续性；过滤阈值也留有余量，不会把大量本可连续的样本误杀。

**类别 2（间接量，一致性检查）**：`min/max_waypoints` 与 `min/max_path_length` 组合会隐含一个"最坏/最好情况平均 xy 步长"：

| 检查 | 公式 | 值 | 连通率 |
|------|------|-----|--------|
| 最坏情况 xy 步长 | `max_path_length / (max_waypoints-1)` = `1.40/79` | 0.0177 | 0.993 |
| 最好情况 xy 步长（参考） | `min_path_length / (min_waypoints-1)` = `0.06/19` | 0.0032 | 0.999 |

即使一条轨迹逼近 `max_path_length=1.40` 且被 `max_waypoints=80` 卡住点数，隐含的平均步长（0.0177m）仍远低于危险区，无 WARNING。

theta 方向没有 `max_theta_length` 等价字段，无法用同样闭式公式推导，改用一次 IK-free 的几何管线复核（2000 次采样，仅跑控制点采样 + B-spline 重采样 + 几何过滤，不跑 WRS IK，因此几秒内完成）：

- `max_adjacent_theta_step` 拒绝率：**1/2000**（几乎不触发）
- 通过几何过滤的候选中，`max_step_theta` 分位数：p50=0.031、p90=0.046、p95=0.050、p99=0.069、p100=0.141 —— 全部低于过滤阈值 `0.15`
- 通过几何过滤的候选中，`max_step_xy` 分位数：p50=0.010、p99=0.015、p100=0.022 —— 全部低于过滤阈值 `0.04`

结论：`min/max_waypoints` 与 `max_path_length` 当前取值不会把 theta/xy 步长顶到 `max_adjacent_*_step` 附近，`target_step_theta=0.05` 的联合弧长重采样按预期工作。

**类别 3（不处理）**：`dense_waypoints`、`min_boundary_margin`、`max_smoothness` 与 `tau_joint` 关节连续性没有直接函数关系，不适合用这套"给定步长测关节距离"的方法验证：

- `dense_waypoints`：纯数值精度参数（弧长积分密采点数），只影响重采样准确度
- `min_boundary_margin`：纯工作空间边界几何检查，与关节连续性无关
- `max_smoothness`：整条轨迹的二阶差分曲率能量，是全局量，不是逐步长的局部量

---

## 5. `benchmark.selector`（Full-DP 两类分类）

每条候选轨迹跑完 Full-DP 后分为 `feasible_trajectory` / `infeasible_trajectory`，否则丢弃。

| 字段 | 当前值 | 含义 |
|------|--------|------|
| `enabled` | `true` | 启用 selector 配额驱动采集 |
| `num_feasible_trajectory` | `0` | 目标 **可行** 轨迹条数 |
| `num_infeasible_trajectory` | `100` | 目标 infeasible 总数（兼容字段；若未单独指定 easy/hard 则对半分） |
| `num_infeasible_easy` | `50` | 目标 **易修** infeasible 条数 |
| `num_infeasible_hard` | `50` | 目标 **难修** infeasible 条数 |
| `hard_broken_window_ratio` | `0.25` | `broken_window_ratio >= 此值` → 判为 hard |
| `hard_pose_feasible_ratio` | `0.50` | `pose_feasible_ratio < 此值` → 判为 hard |
| `max_failed_window_ratio` | `0.90` | infeasible 样本：`failed_windows` 占 H=2 窗口总数的比例上限；超过视为“坏得太多”而丢弃 |
| `min_feasible_quality_gap` | `0.0` | feasible 样本：若 `N_rg=0` 且 `N_sw=0` 且 `J_sFDP ≤ 此值`，视为已最优、不收录 |
| `exclude_boundary_only_failures` | `true` | 若失败窗口触及首尾（window 0 或最后一个），丢弃——repair 优化器不改端点，此类失败结构上不可修 |

**分类规则摘要：**

- **feasible**：Full-DP 成功，且仍有 regrasp/switch 或 Soft-DP 质量可优化空间
- **infeasible**：Full-DP 失败，且失败窗口占比 ≤ `max_failed_window_ratio`，且非首尾失败
- **infeasible 内部分层**（`case_type` 仍为 `infeasible_trajectory`，`meta.infeasible_difficulty` 记录 `easy`/`hard`）：
  - **easy**：`broken_window_ratio < hard_broken_window_ratio` 且 `pose_feasible_ratio >= hard_pose_feasible_ratio`
  - **hard**：否则

> `failed_windows` 仍是 repair 用的局部 \(B_D\) hint（最多 3 个窗口），**不用于** easy/hard 分层；分层看 `broken_window_ratio` 与 `pose_feasible_ratio`。

---

## 6. `jobs`（多任务输出）

每个 job 可覆盖 `output`、`benchmark` 等字段。

| Job | `data_type` | 配额 override | 输出 |
|-----|-------------|---------------|------|
| 0 (smoke) | `bspline_near_infeasible_smoke_bottle_57` | easy 10 / hard 10 / feasible 20 | `./data/bspline_near_infeasible_smoke_bottle_57.pkl` |
| 1 (full) | `bspline_near_infeasible_full_bottle_57` | easy 50 / hard 50 / feasible 100 | `./data/bspline_near_infeasible_full_bottle_57.pkl` |

| 字段 | 含义 |
|------|------|
| `output.out` | 轨迹 cache pkl（v2 格式） |
| `output.summary_out` | 逐 grasp 扁平化 CSV 摘要 |
| `benchmark.max_task_attempts` | 该 job 独立的上限（覆盖顶层 2000） |
| `benchmark.selector.*` | 该 job 独立的配额 / 阈值 override |

---

## 7. 采集流水线（字段如何串联）

```mermaid
flowchart LR
    A[搜索 fixed feasible pairs] --> B[按 mode 采样控制点]
    B --> C[重采样 target_step_xy=0.01]
    C --> D[geometry_filter]
    D --> E[WRS IK + Full-DP]
    E --> F[selector 分类 / 配额]
    F --> G[写入 pkl + summary.csv]
```

调参建议：

- 想要 **更多 hard infeasible**：增大 `heavily_infeasible` 概率、加强其 bump 参数，或降低 `hard_broken_window_ratio` / 提高 `hard_pose_feasible_ratio`
- 想要 **更多 infeasible 通过率**：略增大 `max_failed_window_ratio`，或加强 `repairable_infeasible` 的 bump
- 想要 **更长 / 更难轨迹**：增大 `goal_distance_max`
- 想要 **更细 waypoint**：减小 `target_step_xy_values`（注意 IK 次数线性增加）
- smoke job 通过后，用 full job 放大到 60+60 条做 repair 实验
