# 轨迹采样方法总结

代码位置：`trajectory_cache/control_point_sampler.py`, `bspline_paths.py`, `bspline_perturbations.py`, `geometry_filters.py`, `ideal_selector.py`, `builder.py`。

固定主方案（见 `sample_config_bspline_near_infeasible.json`）：`fixed_feasible_pair` 起止点 + `mild`/`repairable_infeasible`/`heavily_infeasible` 三种扰动模式 + 单一 waypoint 分辨率 `target_step_xy=0.010` + infeasible easy/hard 分层配额。已删除 `switch_prone`/`regrasp_prone`/`near_boundary`/闭环(loop)采样/多分辨率 density sweep 等冗余代码路径。

## 1. 整体流程（`builder.run_simple_bspline_core`）

1. 采样 start/goal（或 `fixed_feasible_pair` 固定模式）→ 采样 B-spline 控制点。
2. 按单一 `target_step_xy` 重采样轨迹。
3. 基础几何过滤（`geometry_filters.base_geometry_rejection_reason`）。
4. WRS IK + Full-DP 硬检验。
5. 按 `ideal_selector.classify_case_type` 分类为 `feasible_trajectory` / `infeasible_trajectory` / 拒绝。
6. 对 infeasible 再按 `broken_window_ratio` + `pose_feasible_ratio` 分层为 `easy` / `hard`，分别计入配额。
7. 达到所有配额（easy/hard/feasible）或达到 `max_attempts` 后停止。

## 2. 起止点采样

`sample_start_goal_task`：从 `fs`（stable placements）采样起始位姿 `p0`，goal 用极坐标偏移采样：
`dist ~ U(goal_distance_min, goal_distance_max)`，`angle ~ U(0, 2π)`，`dtheta ~ U(-goal_dtheta_max, goal_dtheta_max)`。

`bspline_start_goal_mode` 支持：

- `random`（默认）：每次重新采样 start/goal。
- `fixed_feasible_pair`：固定一对起止点，若未直接指定则通过 `search_fixed_feasible_pair` 反复采样直到找到 Full-DP 全程可行（无 failed window）的直线（mild 模式）轨迹作为基准对，保证边界窗口恒可行。这是当前主方案唯一使用的模式。

## 3. B-spline 控制点采样（`control_point_sampler.py`）

`sample_bspline_control_points(p_init, p_goal, num_control_points, mode, ...)`：

- 端点固定为 `p_init`/`p_goal`，中间点在直线插值基础上叠加扰动。
- 扰动分解为：纵向（沿起止方向）、横向（垂直方向）、theta（独立朝向扰动）。
- 支持三种采样模式（按概率 `mode_probabilities` 随机抽取，`sample_mode`）：

| 模式                      | 概率   | 特点                                                         |
| ----------------------- | ---- | ---------------------------------------------------------- |
| `mild`                  | 0.20 | 小幅高斯扰动，接近直线路径，主要用来采 feasible                                |
| `repairable_infeasible` | 0.40 | 多点 local bump（xy+theta），制造局部不可行、易修的轨迹          |
| `heavily_infeasible`    | 0.40 | 更强全局扰动 + 更多/更大 bump，制造难修 infeasible 轨迹          |

其中 `local_bump` 作用于随机选取的若干**内部严格中点**（`local_bump_count` 控制个数），避免失败窗口落在固定端点边界。

## 4. B-spline 轨迹生成（`bspline_paths.py`）

- `generate_bspline_trajectory`：由控制点生成三次 B-spline 曲线（优先 `scipy.make_interp_spline`，否则退化为 de Boor 算法）；theta 先 unwrap 再拟合，输出后 wrap 回 `[-π, π]`；强制首尾点与控制点完全一致。
- `generate_resampled_bspline_trajectory`：先生成稠密曲线（默认 300 点），再按弧长重采样到目标步长 `target_step_xy`（`resample_se2_by_arclength`），输出点数 clamp 在 `[min_waypoints, max_waypoints]`。目前只使用单一 `target_step_xy`（默认 `0.010`），不再对同一控制点做多分辨率 sweep。

重采样支持可选的 `target_step_theta`：按 xy 与 theta 的联合弧长取点。

## 5. 局部扰动/邻域采样（`bspline_perturbations.py`）

`sample_control_point_neighbors`：在已有控制点基础上生成若干"邻居"轨迹，用于局部可改进性（local improvability）测试：

- 每次随机扰动 1 或 2 个中间控制点（`perturb_one_or_two_ctrl_points`），或以 30% 概率（`smooth_ctrl_perturb_prob`）对所有中间点施加高斯包络的平滑整体扰动。
- xy 扰动按纵向/横向分解，标准差 `xy_std`；theta 扰动标准差 `theta_std`。

## 6. 几何过滤（`geometry_filters.py`）

`base_geometry_rejection_reason` 依次检查：工作空间边界、最小边界余量、相邻步长 xy/theta 上限、平滑度（二阶差分能量）、路径长度上下限。

另有 EBM 对齐检查（`ebm_alignment_rejection_reason`，当前未在主流程强制调用）：单步 epsilon、delta-epsilon、两步 xi（对齐 Core EBM-SoftDP 的 `xi = se2[i+2]-se2[i]` 输入）。

## 7. 两类分类 + infeasible 分层（`ideal_selector.py`）

Full-DP 验证后按结果分类：

- **feasible_trajectory**：Full-DP 成功，且非"已最优"（`N_rg>0` 或 `N_sw>0` 或 `J_sFDP > min_feasible_quality_gap`）。
- **infeasible_trajectory**：Full-DP 失败，且 `failed_window_ratio <= max_failed_window_ratio`；可选排除首尾窗口失败（`exclude_boundary_only_failures`）。
- 不满足条件则拒绝，重新采样。

infeasible 内部分层（`meta.infeasible_difficulty`）：

- **easy**：`broken_window_ratio < hard_broken_window_ratio` 且 `pose_feasible_ratio >= hard_pose_feasible_ratio`
- **hard**：否则

分层配额：`num_infeasible_easy` + `num_infeasible_hard`（未单独指定时对 `num_infeasible_trajectory` 对半分）。

> `failed_windows`（Full-DP 输出，最多 3 个）是 repair 的局部 \(B_D\) hint，**不用于** easy/hard 分层。

采样持续直到 easy/hard/feasible 配额都满足或达到 `max_attempts`。
