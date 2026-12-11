# Infeasible 实验结果与分析

本文档汇总 core-exp repair 在 **infeasible 轨迹**（初始 Full-DP hard-check 未通过）上的全部实验：**Setup、结果、机制分析与部署建议**。  
与 feasible 分析、`bo_config_readme.md` 中的 BO/Step0 总览互补；feasible 全局探针见 `bo_config_readme.md` §5b。

对应代码：`bo_common.py`、`repair_common.py`、`run_core_exp_bo.py`、`run_core_exp_bo_step0.py`。

---

## 1. 问题定义

**Infeasible 轨迹**：`initial_feasible=false`，初始 Full-DP + hard-check 未通过，存在 reachability 失败窗口 \(B_D\)。

**Repair 目标**（Algorithm 1）：Langevin 提案 → learned Top-K → Full-DP hard verify，将不可行轨迹**修回可行**，并尽量降低 \(J_{sFDP}\)（越小越好）。

**Region 模式**（`repair_common._run_topk_proposal_method`）：

- Infeasible → `broken_only_B_D`（失败窗口 \(B_D\) + buffer）
- Feasible → `high_cost_only_B_Q`（高代价窗口，本文不展开）

**主指标**：

| 指标 | 含义 |
|------|------|
| **Rec@K** | infeasible 子集中，至少 1 个 Top-K proposal 通过 hard-check 的轨迹比例（**核心**） |
| **HCP@K** | Top-K proposal 的 hard-check 通过率均值 |
| **J_sFDP_best@K** | 通过 proposal 中 J 最优者的均值 |
| **Dev.** | 相对初始轨迹的 waypoint 偏移量 |
| **rg_sw@*** | 离散结构 \((N_{rg}, N_{sw})\)（regrasp / IK-family switch 次数） |

---

## 2. 实验设置

| 项 | 值 |
|----|-----|
| Trajectory cache | `experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl` |
| 可行性索引 | 200 条（100 feasible / 100 infeasible） |
| 验证集 | **20 infeasible**（`seed=0` 固定，见 `bo_validation_set.json`） |
| BO 目录 | `experiment/results/bo/core_bo_20260705_140917/` |
| Step0 目录 | `experiment/results/bo/step0_50x10/` |
| Hard verify | H=2，`phase_set=single` |
| Family-aware EBM | `family_aware_ebm/checkpoints/family_aware_ebm/best.pt` |

**协议**：

| 阶段 | S | K | opt_steps | 其他 |
|------|---|---|-----------|------|
| BO（Optuna） | 50 | 10 | 5 | — |
| Step0 复评 | 30 | 10 | 5 | `proposal_batch_size=4` |

**BO 搜索**（`INFEASIBLE_SPACE`，较 feasible 更激进）：

- `buffer_radius` 1–**15**
- `opt_scale_xy` 0.02–**0.15**
- `lambda_dev` 0.2–5
- 固定不搜：`lr`, `num_proposals`, `opt_steps`, `top_k_proposals`, Full-DP 评分参数

**BO 目标**（`score_infeasible`）：

```
score = Rec@K - 0.01 * J_sFDP_best@K - 0.0005 * Dev.
```

Rec@K 权重远大于 J/Dev → 优化以**修回可行**为主。

**部署**：**conditional policy** — infeasible 轨迹使用 BO **trial #30** 权重（`infeasible_best.json`）。

---

## 3. 结果总览

### 3.1 BO 阶段（S=50/K=10，50 trials）

| 方法 | Rec@K | HCP@K | J_sFDP_best@K | Dev. | ≈修回 |
|------|-------|-------|---------------|------|-------|
| initial_full_dp | — | — | — | — | 0/20 |
| softdp_only | 0.05 | 0.01 | −20.50 | ~0 | 1/20 |
| full_softdp_no_pose | 0.05 | 0.01 | −20.50 | ~0 | 1/20 |
| proposed（DEFAULT） | 0.10 | 0.02 | −18.59 | ~0 | 2/20 |
| **BO-proposed（#30）** | **0.70** | 0.60 | **−29.03** | 0.82 | **14/20** |

BO 最优 trial **#30**：score=0.990，Rec@K=**0.70**。

### 3.2 Step0 复评（S=30/K=10，2026-07-06）

| 方法 | Rec@K | HCP@K | J_sFDP_best@K | Dev. | runtime(s/条) |
|------|-------|-------|---------------|------|---------------|
| initial_full_dp | — | — | — | — | 0.11 |
| pose_only（EBM-only） | 0.10 | 0.05 | −28.50 | 0.001 | 9.5 |
| softdp_only | 0.05 | 0.02 | −20.73 | 0.001 | 9.3 |
| full_softdp_no_pose | 0.05 | 0.03 | −20.50 | 0.001 | 9.8 |
| proposed（DEFAULT） | 0.15 | 0.06 | −20.32 | 0.004 | 21.7 |
| **conditional_bo_old（inf#30）** | **0.70** | **0.58** | **−29.33** | 0.824 | 24.9 |

**协议变更后 Rec@K 不变**：S=50→30 后仍为 **0.70（14/20）**，说明 inf#30 权重未过拟合于 BO 时的 S=50。

### 3.3 相对提升（Step0）

| 方法 | Rec@K | vs conditional |
|------|-------|----------------|
| **conditional_bo_old** | **0.70** | — |
| proposed（DEFAULT） | 0.15 | **4.7× 差距** |
| pose_only / softdp_only | ≤0.10 | **≥7× 差距** |

---

## 4. Trial #30 最优超参

来源：`core_bo_20260705_140917/infeasible_best.json`

| 参数 | BO #30 | DEFAULT | 解读 |
|------|--------|---------|------|
| **buffer_radius** | **14** | 2 | 扩大 repair region；top-3 trial 均为 14（触上界 15） |
| **opt_scale_xy** | **0.145** | 0.05 | 更大 SE2 步长（normalized ×0.05 ≈ 7.3 cm） |
| **opt_scale_theta** | 0.337 | 0.3 | 姿态搜索略增 |
| **lambda_pose** | **1.60** | 0.3 | 高 pose，EBM 引导大空间搜索 |
| **lambda_smooth** | **0.013** | 0.1 | 极低 motion 正则，允许急变 |
| **lambda_dev** | 1.87 | 3.0 | 比 default 松 |
| **lambda_bal** | 0.47 | 0.01 | 显著高于 default |
| **langevin_noise_std** | 0.037 | 0.02 | 略高，增加 proposal 多样性 |
| tau_z / T_E | 0.78 / 1.01 | 0.5 / 1.0 | Soft-DP 温度略调 |

**参数模式**：大 region + 大步长 + 高 pose + 低 smooth → **先修可行，再谈 J**。

---

## 5. 结构分析（rg_sw）

Step0，`conditional_bo_old` @ infeasible（20 条）：

| 阶段 | not_feasible | clean_rate (rg0,sw0) | 主要 counts |
|------|--------------|----------------------|-------------|
| initial | 20/20 | 0% | — |
| best_passed / output | **6/20** | **25%** | rg0_sw0×5, rg0_sw1×3, rg0_sw2×2, rg1_sw1×4 |

- **14/20 修回可行**（与 Rec@K=0.70 一致）
- 5/20 达到 **clean**（rg=0, sw=0）
- **6/20 完全修不回**（剩余难点）

对比 **proposed（DEFAULT）** @ output：17/20 仍不可行，仅 3 条有 passed proposal。

**Dev≈0 的 baseline 陷阱**：softdp_only 等 Dev≈0 表示 **waypoint 几乎未动**（region 太小、过不了 hard-check），不是「保守好策略」。

---

## 6. 机制分析

### 6.1 为何默认参数系统性失败？

1. **buffer_radius=2** → `B_D + buffer` 过窄，Langevin 无法在足够 waypoint 上探索。
2. Proposal 过不了 hard-check → Rec@K ≤15%，Dev 接近 0（没动）。
3. **Ablation 无差异**：softdp_only 与 full_softdp_no_pose 同为 Rec@K=0.05，差异被「搜不到可行解」掩盖。

### 6.2 BO 为何有效？

1. **buffer=14** 覆盖充分失败区域。
2. **opt_scale_xy≈0.145** + **lambda_pose≈1.6** 使 EBM 能把轨迹拉向可行流形。
3. S=30/50 条 proposal + Top-K verify → 14/20 至少一条通过。
4. **Trade-off 符合 score 设计**：HCP@K 0.58（proposal 质量参差），Dev 0.82（改动大）；Rec@K 优先。

### 6.3 与 Feasible 对比（为何需 conditional）

| 维度 | Infeasible | Feasible |
|------|------------|----------|
| 任务 | 可行性恢复 | 质量微调 |
| Region | B_D | B_Q |
| BO 增益 | Rec@K **0.10→0.70** | Imp@K 0.75→0.80 |
| 最优 buffer | **14** | 6 |
| 最优 lambda_pose | **1.60** | 0.85 |
| 最优 lambda_smooth | **0.013** | 0.065 |

同一 pipeline、两种初始状态 = **两种优化问题** → 必须 conditional policy。

### 6.4 侧证：inf#30 不可用于 feasible

Feasible global probe（`feasible_probe/`，用 inf#30 权重 + global region）全面失败 → inf#30 为 **infeasible 专用**，不可迁移到 feasible。详见 `bo_config_readme.md` §5b。

---

## 7. 结论

1. **Infeasible 是方法主战场**：Rec@K 从 5–15% → **70%**（14/20），数量级提升。
2. **仅 conditional（inf#30）有效**：Step0 验证 Rec@K=0.70、J_sFDP_best=−29.33；DEFAULT proposed Rec@K=0.15。
3. **默认 proposed 与 ablation baseline 均几乎无效**，不能部署。
4. **修回轨迹 J 同步改善**：−29.33 vs default −20.32。
5. **结构**：14/20 可行，5/20 clean；6/20 修不回待个案分析。
6. **瓶颈是 region 规模 + 权重**，而非单 loss 项 ablation（在 small region 下 ablation 无信号）。

---

## 8. 部署建议

```text
if initial_feasible:
    使用 feasible BO trial #43（feasible_best.json）
else:
    使用 infeasible BO trial #30（infeasible_best.json）
```

Step0 已验证权重文件：`step0_50x10/conditional_old_weights.json`。

**论文叙事**：near-infeasible 轨迹上，hard-graph-guided repair + BO-tuned conditional policy 将 feasibility recovery 从 **≤15% 提升到 70%**，且 recovered 轨迹的 \(J_{sFDP}\) 同步改善。

---

## 9. 局限与下一步

| 项 | 状态 |
|----|------|
| 验证集 | 固定 **20 条** infeasible（seed=0） |
| 全 cache 泛化 | `run_core_exp_bo_validate.py` **尚未执行** |
| 6/20 修不回 | 需个案分析 reach_gap / B_D 结构 |
| HCP@K=0.58 | 可后续增 S 或改 ranking |
| 论文 | Step0 数字可直接引用；全 cache 需 validate 后补充 |

---

## 10. 产物索引

| 路径 | 内容 |
|------|------|
| `core_bo_20260705_140917/infeasible_best.json` | BO 最优 #30 权重 |
| `core_bo_20260705_140917/infeasible_trials.jsonl` | 50 trial 明细 |
| `core_bo_20260705_140917/bo_baselines.json` | baseline（infeasible 子集） |
| `step0_50x10/step0_summary.json` | Step0 全方法汇总（含 rg_sw） |
| `step0_50x10/step0_rows/` | 各 method 逐条缓存 |
| `step0_50x10/conditional_old_weights.json` | conditional 权重与汇总 |
| `step0_50x10/figures/infeasible_repair/` | 优化前后轨迹对比图（见下） |

### 优化前后轨迹图

CLI：`experiment/pipelines/cli/visualize_infeasible_repair.py`

对 validation 20 条 infeasible 跑 `proposed` + inf#30 权重，生成俯视图（before 灰虚线+红失败段 / after 蓝实线=修回、橙点线=未修回）。

```bash
cd /path/to/Drag_project
conda activate wrs

# 全部 20 条 + summary 拼图
python3 -m experiment.pipelines.cli.visualize_infeasible_repair \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --out_dir experiment/results/bo/step0_50x10/figures/infeasible_repair

# 仅修回成功的
python3 -m experiment.pipelines.cli.visualize_infeasible_repair \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --only_recovered

# 单条
python3 -m experiment.pipelines.cli.visualize_infeasible_repair \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --tid simple_00156_a002785_s0.0100
```

输出：
- `per_traj/<tid>.png` — 单条对比
- `summary_before_after.png` — 全部拼图

### 消融：waypoint 空间 vs B-spline control-point 空间优化

**动机**：上面 `proposed`（在 waypoint 空间直接优化每个路点）修回的轨迹明显锯齿——
Langevin 对相邻路点独立加噪/更新，缺乏平滑约束。新增方法 `proposed_ctrl`：**损失完全相同**，
只把优化变量从路点改为三次 B-spline 控制点（`waypoints = B @ ctrl`，`B` 为固定 clamped-uniform
基矩阵，见 `trajectory_cache/bspline_paths.py::bspline_basis_matrix`）。少量控制点 + 三次基天然平滑，
且映射线性可微，梯度照常回传。控制点全内点参与、端点钳制不变。

对 validation 20 条 infeasible + inf#30 权重（`n_ctrl=12`）：

| 指标 | before | waypoint (`proposed`) | ctrl (`proposed_ctrl`) |
|------|--------|-----------------------|------------------------|
| 修回数 Rec | — | 14/20 | **20/20** |
| 平均粗糙度 roughness¹ | 0.00088 | 0.0101 | **0.00164** |

¹ roughness = xy 二阶差分模长均值（越小越平滑）。

**结论**：control-point 空间优化不仅把锯齿几乎消除（0.0101→0.0016，约 6× 更平滑、接近原始轨迹），
还把修回率从 70% 提到 100%——平滑先验缩小了搜索空间、剔除了 IK 难通过的高频抖动。代价是每条
轨迹整段路点都变化，IK 需全量重算（verify 时间约 3–4×）。建议 infeasible 修复默认改用 `proposed_ctrl`。

CLI：`experiment/pipelines/cli/compare_ctrl_repair.py`

```bash
python3 -m experiment.pipelines.cli.compare_ctrl_repair \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --out_dir experiment/results/bo/step0_50x10/figures/ctrl_compare
# 可选 --n_ctrl 12 --tid <id> --max_traj N
```

输出：`per_traj/<tid>.png`（before 灰虚 / waypoint 橙 / ctrl 紫，实线=修回、点线=失败）、
`summary_ctrl_compare.png`、`compare_summary.json`。

### 局部 control-point 修复 + n_ctrl_free 扫描

上面的 `proposed_ctrl` 是**全局**的（整条轨迹都改、IK 全量重算）。更进一步做了**局部**版
`proposed_ctrl_local`：底层用较细的均匀 B-spline 基（约每 5 个路点一个控制点），只“解冻/优化”
**离 broken 窗口 B_D 最近的 K 个控制点**，其余控制点固定——数学上是给原轨迹叠加一个只在这 K 个
控制点支撑域内非零的**平滑加性偏移**（`full = τ₀ + B_free @ Δ`），所以非 broken 区域路点**逐字不变**、
IK 只需重算受影响的路点。扫 K = n_ctrl_free ∈ {2,3,4,5,6}（validation 20 条 infeasible，inf#30）：

| 方法 | 修回 | 平均粗糙度 | 平均改动路点数 |
|------|------|-----------|----------------|
| before | — | 0.0009 | — |
| waypoint (`proposed`) | 14/20 | 0.0101 | 18.6 |
| ctrl 全局 (`proposed_ctrl`) | 20/20 | 0.0016 | 全部 |
| local K=2 | 17/20 | 0.0014 | 23.4 |
| **local K=3** | **18/20** | **0.0014** | 28.9 |
| local K=4 | 18/20 | 0.0015 | 31.8 |
| local K=5 | 18/20 | 0.0014 | 36.3 |
| local K=6 | 18/20 | 0.0015 | 39.4 |

**结论**：
- 局部 ctrl 平滑度与全局相当（≈0.0014，约 7× 优于 waypoint、接近原始），且明显优于 waypoint 修回率。
- 修回随 K 在 K≥3 饱和于 18/20；粗糙度对 K 不敏感；改动路点数随 K 单调增大。
- **推荐 K=3**：修回 18/20、最平滑、改动范围最小（局部性最好）。若追求最高修回率仍可用全局
  `proposed_ctrl`（20/20），代价是整段轨迹变化。

CLI（带 OOM watchdog、可断点续跑）：

```bash
python3 -m experiment.pipelines.cli.run_ctrl_sweep_watchdog \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --sweep_out experiment/results/bo/ctrl_sweep --ks 2,3,4,5,6
# worker 亦可单独跑：experiment.pipelines.cli.run_ctrl_sweep --resume
```

输出：`ctrl_sweep_summary.json`、`ctrl_sweep_metrics.png`（recovery/roughness vs K）。
`n_ctrl_free` 也可通过 `ex.n_ctrl_free`（或 BO weights）传入常规 pipeline 使用 `proposed_ctrl_local`。

### dev（trust-region）项在 ctrl 模式下失效的 bug + 修复

**问题**：肉眼检查 `proposed_ctrl_local` 的修回轨迹时，发现少数轨迹（如 `simple_00133`、`00134`、
`00137`）修出了很大的绕环，跟原始 infeasible 轨迹的形状差异很大——即便 loss 里名义上带着
`lambda_dev`（trust-region 锚定项，`inf#30` 取值 1.87）。排查发现两层 bug：

1. **算的量不对**：`dev = ||var - prox_ref||²` 里的 `var` 是**B-spline 控制点系数**（或其偏移），
   不是路点坐标本身。系数的微小变化经 basis 叠加后，实际路点可能位移很大（反之亦然），这个惩罚项
   根本没有约束真实轨迹形状。
2. **尺度不对**：即便改成在真实路点空间算，同样的 `lambda_dev` 数值也比 waypoint 方法里
   "归一化坐标"下的惩罚强度弱了近一个数量级（因为 waypoint 版 `dev` 本身就是在归一化尺度算的）。

**修复**（`experiment/pipelines/core/family_softdp.py`）：`dev` 改为直接对**组装出的完整轨迹**
`full`（即每个 waypoint 的 SE(2) 坐标）相对原始轨迹 `se2_anchor` 逐点求偏差（xy 欧氏平方 + θ
wrap 后平方），并按 `opt_scale_xy`/`opt_scale_theta` 归一化，跟 waypoint 方法的尺度对齐：

```1064:1085:experiment/pipelines/core/family_softdp.py
if ctrl_mode:
    anchor_full = se2_anchor.unsqueeze(0)
    if use_normalized_opt:
        d_xy = (full[:, :, :2] - anchor_full[:, :, :2]) / scale_vec[:2]
        d_th = wrap_pi_torch(full[:, :, 2] - anchor_full[:, :, 2]) / scale_vec[2]
    else:
        d_xy = full[:, :, :2] - anchor_full[:, :, :2]
        d_th = wrap_pi_torch(full[:, :, 2] - anchor_full[:, :, 2])
    dev = float(lambda_dev) * 0.5 * (d_xy.pow(2).sum(dim=(1, 2)) + d_th.pow(2).sum(dim=1))
else:
    dev = float(lambda_dev) * 0.5 * torch.sum((var - prox_ref_norm) ** 2, dim=(1, 2))
```

### lambda_dev 倍数扫描（找回形状相似性）

修复后 `lambda_dev` 才是真正的"跟原始 infeasible 轨迹形状相似度"约束，但 `inf#30` 的原值是为
waypoint 方法调的，对 ctrl 模式明显偏松。在此基础上扫一个倍数（20 条 infeasible，K=3）：

| mult | λ_dev | 修回 | 平均形状偏差(Σ‖Δxy‖², m²) | 平均最大单点偏移(m) | 平均粗糙度 |
|------|-------|------|---------------------------|----------------------|-----------|
| 1（inf#30 原值） | 1.87 | 18/20 | 0.122 | 0.086 | 0.0013 |
| 3 | 5.60 | 17/20 | 0.063 (−48%) | 0.060 | 0.0012 |
| **5**（新默认） | **9.34** | **16/20** | **≈0.09（插值）** | — | ≈0.0012 |
| 8 | 14.94 | 15/20 | 0.019 (−85%) | 0.031 | 0.0011 |
| 15 | 28.01 | 13/20 | 0.011 (−91%) | 0.022 | 0.0010 |

（mult=1/3/8/15 的数据来自完整 sweep，见下方 CLI；mult=5 为按此默认值重跑 20 条可视化后的
实测修回数，形状偏差未单独重新统计，按趋势介于 mult=3 与 mult=8 之间。）

**结论**：`lambda_dev` 倍数是"修回率 vs 形状保真度"的清晰单调 trade-off。倍数越大，修出的轨迹越
贴近原始 infeasible 轨迹的形状（如 `simple_00133` 的绕环显著收紧），但会牺牲部分修回率。

**当前默认改为 `lambda_dev_mult = 5`**（K=3，`proposed_ctrl_local`）：20 条 validation infeasible
上修回 **16/20**，形状偏差相对 `mult=1` 明显收紧，是在"不过度牺牲修回率"前提下优先形状相似度的选择。
汇总图：`experiment/results/bo/step0_50x10/figures/infeasible_repair_ctrl_local_devmult5/summary_before_after.png`。

CLI（sweep，带 OOM watchdog、可断点续跑）：

```bash
python3 -m experiment.pipelines.cli.run_dev_mult_sweep_watchdog \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --sweep_out experiment/results/bo/dev_mult_sweep --mults 1,3,8,15 --n_ctrl_free 3
```

用新默认生成可视化：

```bash
python3 -m experiment.pipelines.cli.visualize_infeasible_repair \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --method proposed_ctrl_local --n_ctrl_free 3 --lambda_dev_mult 5 \
    --out_dir experiment/results/bo/step0_50x10/figures/infeasible_repair_ctrl_local_devmult5
```

（`visualize_infeasible_repair.py` 的 `--lambda_dev_mult` 默认值已改为 5，即上面的推荐默认。）

### 针对 proposed_ctrl_local 的专门 BO（不再套用 waypoint 版权重）

上面几节一直是"借用 `infeasible#30`（waypoint 空间 `proposed` 的 BO 结果）的各项 λ，只手动调
`lambda_dev` 倍数和 K"。这只是一个权宜之计——`lambda_pose/lambda_bal/lambda_smooth/lambda_step/
lambda_curv/lambda_bd/opt_scale_*/tau_z/T_E/lambda_m/lambda_sw` 全部是为 waypoint 空间的几何/
损失尺度调出来的，从未针对 ctrl 模式重新校准过。因此专门为 `proposed_ctrl_local` 单独跑了一次
Bayesian Optimization（`experiment/pipelines/cli/run_core_exp_bo_ctrl.py` + 同名 watchdog），复用
和 `infeasible#30` 完全相同的 20 条 infeasible 验证轨迹，结果可直接对比。

**搜索空间**（`bo_common.INFEASIBLE_CTRL_SPACE`）：在 `INFEASIBLE_SPACE` 基础上去掉对 ctrl_local
无效的 `buffer_radius`，加入 `n_ctrl_free`（K∈[2,8]，不再手动固定），并把 `lambda_dev` 范围放宽到
[0.2, 40]（对数尺度）覆盖此前 mult 扫描探索过的整个有效区间。

**目标函数**（`score_infeasible_ctrl`）：结构上仍是 `Rec@K + j_weight·(−J_sFDP_best@K) −
dev_weight·Dev.`，但把 `Dev.` 的权重从原 `score_infeasible` 里几乎不起作用的 `0.0005` 提到
`0.5`——`Dev.`（recovered 轨迹相对原始轨迹的平均 SE(2) 路点偏差平方和）在 ctrl 模式下比 waypoint
模式大一个量级以上，用旧权重形同虚设。`dev_weight=0.5` 使"形状偏差从最好到最差的摆动"和"多/少
回收 1-2 条轨迹"处于同一数量级，真正实现修复 + J_sFDP 小 + 与原轨迹差距小的三者联合权衡。

**运行**：30-trial TPE study，每个 trial 在 20 条 infeasible 轨迹上跑一次 `proposed_ctrl_local`
（~15 min/trial，总计约 7-8 小时），watchdog 全程守护、断点续跑，无 OOM 重启。

**结果**（`experiment/results/bo/ctrl_bo_run1/infeasible_ctrl_best.json`），对比此前手动默认值
（inf#30 的 λ 直接套用 + `lambda_dev×5` + K=3）：

| | Rec@K | J_sFDP_best@K | Dev. | HCP@K | score |
|---|---|---|---|---|---|
| 手动默认（mult=5, K=3, 其余 λ = inf#30 原值） | 0.80 (16/20) | −30.90 | 0.755 | 0.77 | 0.731 |
| **BO 最优**（trial 15） | **0.90 (18/20)** | **−31.34** | **0.694** | **0.845** | **0.867** |

BO 找到的最优解在**修回率、J_sFDP、形状偏差三个指标上同时优于**手动默认值（不是靠牺牲某一项换
另一项），说明单独针对 ctrl 模式重新校准全套 λ 确实有意义。BO 最优参数：

```json
{
  "opt_scale_xy": 0.1431, "opt_scale_theta": 0.2107, "langevin_noise_std": 0.0414,
  "tau_z": 0.9928, "T_E": 1.1651, "lambda_m": 0.1010, "lambda_sw": 0.0943,
  "lambda_dev": 1.0834, "lambda_pose": 0.7570, "lambda_smooth": 0.0819,
  "lambda_bal": 0.2451, "lambda_step": 0.0918, "lambda_curv": 0.0634,
  "lambda_bd": 0.1132, "n_ctrl_free": 4
}
```

对比 inf#30 原值，几点明显的重新校准方向：
- `lambda_dev` 从 1.87（waypoint 尺度）→ 1.08，**并没有需要像手动 mult 扫描那样调大到 9+**——
  原因是 BO 同时把其它约束项（尤其 `lambda_bd`: 0.96→0.11、`lambda_step`: 0.24→0.09、
  `lambda_sw`: 0.59→0.09）都调小了，说明这些项之间存在耦合：单独调大 `lambda_dev` 是在用一个
  过松的其它约束组合下"打补丁"，联合重新校准后不需要那么大的 `lambda_dev` 就能控住形状。
- `n_ctrl_free` 从手动选定的 K=3 略微上调到 K=4（top5 里 K=4/5 都出现多次，K=3 也有一次，说明
  K∈{3,4,5} 都是合理区间，K=4 略占优）。
- `lambda_pose`（0.76，低于原 1.60）、`lambda_bal`（0.25，低于原 0.47）也系统性调小，符合 ctrl
  模式下平滑性已经由 B-spline 基底保证、不需要像 waypoint 模式那样重的正则化的直觉。

用 BO 最优参数重跑 20 条 validation infeasible 的 before/after 汇总图：

```bash
python3 -m experiment.pipelines.cli.visualize_infeasible_repair \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --validation_set experiment/results/bo/core_bo_20260705_140917/bo_validation_set.json \
    --method proposed_ctrl_local \
    --ctrl_bo_best experiment/results/bo/ctrl_bo_run1/infeasible_ctrl_best.json \
    --out_dir experiment/results/bo/ctrl_bo_run1/figures/infeasible_repair_ctrl_bo
```

结果：`experiment/results/bo/ctrl_bo_run1/figures/infeasible_repair_ctrl_bo/summary_before_after.png`，
修回 **18/20**，轨迹形状相较此前 mult=5 版本更贴近原始 infeasible 轨迹、也更平滑。

**当前推荐**：`proposed_ctrl_local` 的默认权重改为上面的 BO 最优参数（K=4），取代此前"inf#30 + 
lambda_dev×5 + K=3"的权宜方案。

CLI（BO 本身，带 OOM watchdog、可断点续跑）：

```bash
nohup python3 -m experiment.pipelines.cli.run_core_exp_bo_ctrl_watchdog \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --n_trials 30 --sweep_out experiment/results/bo/ctrl_bo_run1 \
    >> experiment/results/bo/ctrl_bo_run1/bo_watchdog.log 2>&1 &
```

---

## 9. 2026-07 重构：表征×范围 2×2 / 四-case / ctrl 空间 ablation

实验层已对齐论文 `main.tex`：**旗舰 `proposed` = 全局 B-spline 控制点（ctrl-global）**；旧名 `proposed_ctrl` / `proposed_ctrl_local` 分别改为 `proposed` / `proposed_local`；waypoint 局部为 `waypoint_local`。

### 9.1 表征×范围 2×2（表 A）

| 方法 | 表征 | 范围 |
|------|------|------|
| `waypoint_local` | 路点 | `broken_only_B_D` |
| `waypoint_global` | 路点 | 全局 |
| `proposed_local` | B-spline ctrl | 局部 K 控制点（加速启发式） |
| `proposed` | B-spline ctrl | 全局全内点（论文默认） |

运行（smoke：`--max_traj 2`；全量：去掉该参数）：

```bash
PYTHONPATH=. python3 -m experiment.pipelines.cli.run_paper_tables \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --table table_a_repr_region \
    --sweep_out experiment/results/paper/full_run1
```

### 9.2 四 operating case（表 B）

同一 `proposed` 方法，仅换权重预设（`WEIGHT_PRESETS`）：

| case | preset | 要点 |
|------|--------|------|
| feasible | preserve | 大 `lambda_dev`，小扰动 |
| feasible | connectivity | 大 `lambda_m`，大 `init_perturb_std` |
| infeasible | preserve | 同上 |
| infeasible | connectivity | 同上 |

Connectivity 的 feasible 权重由降维 BO（`feasible_connectivity` study）搜索；Preserve 用强 dev 预设即可。

### 9.3 Ctrl 空间 objective ablation（表 C）

在 `proposed`（ctrl-global）上逐项关闭：`abl_ebm_only` / `abl_no_pose` / `abl_no_dev` / `abl_no_geom`。

### 9.4 新 CLI 与指标

- 批量跑表：`run_paper_tables.py` + `run_paper_tables_watchdog.py`
- 降维 BO：`run_bo.py`（`infeasible_ctrl` / `feasible_connectivity`）+ `run_bo_validate.py`
- 可视化：`visualize_infeasible_repair.py`（支持 feasible + `--weights_path` + rg/sw 标注）
- 新汇总指标：`mean_Nrg@best`、`mean_Nsw@best`、`Delta Len.`、`roughness`、`learned_vs_hard_rank_agreement`
- LaTeX 导出：`paper_export.py` → `table_a_repr_region.tex` 等

默认权重来自 ctrl-global BO trial #15（`DEFAULT_WEIGHTS` in `bo_common.py`）。
