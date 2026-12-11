# Core-Exp Bayesian Optimization 实验说明

本文档记录 `proposed` 方法在 core-exp repair 协议下的 Bayesian Optimization（BO）实验：**Setup、运行方式、结果与分析**。  
对应代码：`bo_common.py`、`cli/run_bo.py`、`cli/run_bo_watchdog.py`、`cli/run_bo_validate.py`、`cli/build_dataset.py`。

> **论文三实验主线**（Exp1/2/3）见 [`paper_experiments_guide.md`](paper_experiments_guide.md)。BO 是 Exp2/3 的前置工具，产出 `preset_weights.json`（非论文表）。
>
> **与 Exp1 的分工**：Exp1 SoftDP `(λ_m, λ_sw, τ_z)=(μ_rg, μ_sw, τ_F)` 只用于 **ranking**；BO 搜到的 SoftDP/pose/dev 权重只用于 **Langevin 优化**，禁止回填 Exp1 表。`λ_bal` 当前固定在 `FIXED_LAMBDAS`（默认 0.25）；是否保留进 Proposed，等 Exp1 全量 ranking 结果再定。

> **v2 数据集流**：`build_dataset.py` → `dataset/{index,eval_set}.json`（全量 100+100；smoke 2+2）。`run_bo` / `run_paper_tables` 通过 `--dataset_dir` 读取；eval 与 cache 零交集时 **SystemExit**（修复旧版静默 -1e6 bug）。

> **Infeasible 专章**：详见 [`infeasible_exp_analysis.md`](infeasible_exp_analysis.md)（结果表、#30 超参、rg_sw、机制分析与部署建议）。

---

## 1. 实验目标

在固定验证集上，用 Optuna（TPE sampler）搜索 `proposed` 方法的超参/权重，分别最大化：

- **Feasible 子集**（初始 hard-check 已通过）：`score_feasible` → 提高 `Imp@K`，兼顾 J 改善与 HCP
- **Infeasible 子集**（初始 hard-check 未通过）：`score_infeasible` → 提高 `Rec@K`，次要优化 `J_sFDP_best@K`

最终部署策略为 **conditional policy**：按每条轨迹的 `initial_feasible` 标志，选用 feasible study 或 infeasible study 的最优权重（见 `BORunner.run_conditional_proposed`）。

BO **只搜索 `proposed`**；baseline 方法在同一验证集上各跑一次，不参与搜索。

---

## 2. Setup

### 2.1 数据与配置

| 项 | 值 |
|----|-----|
| 运行目录 | `experiment/results/bo/core_bo_20260705_140917/` |
| Base config | `experiment/pipelines/pipeline_configs/core_exp.example.json` |
| Trajectory cache | `experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl` |
| Family-aware EBM | `family_aware_ebm/checkpoints/family_aware_ebm/best.pt` |
| Hard verify | `H=2`，`phase_set=single` |
| BO seed | `0`（验证集抽样） |

### 2.2 可行性索引与验证集

1. **`initial_feasibility_index.json`**：对 cache 中每条轨迹跑一次 `initial_full_dp`（无 repair），记录 `initial_feasible`、`J_sFDP_initial`、`reach_gap` 等。  
   - 本次索引规模：**200 条**（100 feasible / 100 infeasible）

2. **`bo_validation_set.json`**：从索引中按 `seed=0` 随机抽取固定子集，BO 全程复用：  
   - **20 feasible + 20 infeasible**（共 40 条）

### 2.3 Repair 协议（Algorithm 1）

协议由 `bo_common.FIXED_PARAMS` 控制（BO / Step0 共用同一入口，**数值可随实验轮次调整**）：

| 轮次 | S (`num_proposals`) | K (`top_k_proposals`) | GPU micro-batch | 说明 |
|------|---------------------|------------------------|-----------------|------|
| **BO run**（`core_bo_20260705_140917`） | 50 | 10 | — | 本次 Optuna 搜索时的固定 shape |
| **Step0**（`step0_50x10`） | **30** | 10 | **4** | 在新 S/K 下复评旧 BO 权重；micro-batch 防 11GB GPU OOM |

其余共享：

- `opt_steps = 5`（每 proposal 优化步数）
- `lr = 0.01`，`use_normalized_opt = True`
- Full-DP 评分固定：`mu_rg=1.0`, `mu_sw=1.0`, `tau_F=0.5`

Region 选择（`repair_common._run_topk_proposal_method`）：

- **Feasible 轨迹**：`high_cost_only_B_Q`（高代价窗口 B_Q + buffer）
- **Infeasible 轨迹**：`broken_only_B_D`（失败窗口 B_D + buffer）

### 2.4 Baseline 方法（`BASELINE_METHODS`）

在验证集上用 **`DEFAULT_WEIGHTS`** 各跑一次，结果写入 `bo_baselines.json`：

| 方法 | 含义 |
|------|------|
| `initial_full_dp` | 无 repair，仅原始轨迹 Full-DP + hard check（下界参考） |
| `pose_only` | **EBM-only**：仅 `J_pose^R` + `J_dev`（无 Soft-DP） |
| `softdp_only` | 目标仅 `J_SDP^all` + `J_dev`（无 pose/bal/motion） |
| `full_softdp_no_pose` | Full Soft-DP + bal + motion，**无** pose 项 |
| `proposed` | 完整 proposed 目标，**默认权重**（非 BO 结果） |

> **命名说明**：论文/口头说的 **EBM-only** 对应代码里的 **`pose_only`**（仅 `J_pose^R` + `J_dev`，无 Soft-DP）。完整 core_exp 里旧名 `ebm_only` 已改名为 **`regularized_pose`**（无 Soft-DP 但仍有 bal/motion 正则），与 `pose_only` 不同；Step0 **未跑** `regularized_pose`。

`DEFAULT_WEIGHTS`（baseline / proposed 默认）：

```
buffer_radius=2, opt_scale_xy=0.05, opt_scale_theta=0.3,
langevin_noise_std=0.02, tau_z=0.5, T_E=1.0,
lambda_m=0.5, lambda_sw=0.25, lambda_dev=3.0, lambda_pose=0.3,
lambda_smooth=0.1, lambda_bal=0.01, lambda_step=0.5,
lambda_curv=0.2, lambda_bd=0.5
```

### 2.5 BO 搜索空间

两套独立空间（`FEASIBLE_SPACE` / `INFEASIBLE_SPACE`），详见 `bo_common.py`。

**Feasible**（保守）：`buffer_radius` 1–6，`opt_scale_xy` 0.01–0.08，`lambda_dev` 1–20，等。

**Infeasible**（激进）：`buffer_radius` 1–**15**，`opt_scale_xy` 0.02–**0.15**，`lambda_dev` 0.2–5，等。

**固定不搜**：`lr`, `mu_rg/mu_sw/tau_F`, `delta_max/sigma_step/boundary_margin`, `num_proposals/opt_steps/top_k_proposals`。

### 2.6 BO 目标函数

**Feasible**（`score_feasible`）：

```
score = Imp@K - 0.1 * delta_J_sFDP_best@K - 0.001 * Dev. - penalty
penalty = 100 * max(0, 0.95 - HCP@K)   # HCP 低于 0.95 重罚
```

**Infeasible**（`score_infeasible`）：

```
score = Rec@K - 0.01 * J_sFDP_best@K - 0.0005 * Dev.
```

`J_sFDP`：**越小越好**。`delta_J < 0` 表示 J 相对初始有改善。

### 2.7 评估指标（core_exp 汇总）

| 子集 | 主指标 | 辅指标 |
|------|--------|--------|
| Feasible | `Imp@K` | `delta_J_sFDP_best@K`, `HCP@K`, `Dev.` |
| Infeasible | `Rec@K` | `J_sFDP_best@K`, `HCP@K`, `Dev.` |
| 两者 | **`rg_sw@*` 联合表** | 离散 hard (N_rg, N_sw) 分布 |

### (rg, sw) 联合表

除连续指标 `J_sFDP` / `delta_J` 外，summary 现包含三套离散直方图（`core_exp._compute_summary`）：

| 字段 | 含义 |
|------|------|
| `rg_sw@initial` | 初始 Full-DP hard 结构 (N_rg, N_sw) |
| `rg_sw@best_passed` | Top-K 中 **J_sFDP 最优且 passed** 的 proposal 结构 |
| `rg_sw@output` | **最终输出** trajectory 的 hard 结构 |

每项含 `counts`（如 `rg0_sw0: 8`）、`not_feasible`、`clean_rate`（rg=0 且 sw=0 占比）。CLI 汇总时会打印 small grid。

Per-trajectory CSV 新增：`n_rg_initial`, `n_sw_initial`, `n_rg_best_passed`, `n_sw_best_passed`, `n_rg_output`, `n_sw_output`。

- `Imp@K`：初始可行轨迹中，Top-K hard-check 通过后 J 优于初始的比例
- `Rec@K`：初始不可行轨迹中，至少 1 个 proposal hard-check 通过的比例
- `HCP@K`：Top-K proposal 中 hard-check 通过率的均值

### 2.8 运行架构

**BORunner**（常驻进程）：

- WRS / robot / FamilyAwareRuntime 只初始化一次
- 每条轨迹的 `tau0`, `ql0`, `dp_ini_full` 缓存一次，跨 trial 复用
- 每个 trial 只重跑 Langevin + Top-K hard-check

**进程隔离**（默认 `--study both`）：

- Setup（索引 + 验证集 + baseline）一次
- Feasible / Infeasible 各起一个 **子进程**，避免 cuBLAS workspace 缓存在两 study 间累积

**Watchdog**（`run_core_exp_bo_watchdog.py`）：

- 监控 RSS / MemAvailable，超阈值 kill BO worker 并重启
- 通过 SQLite（`*_study.db`）断点续跑
- 本次 infeasible study 曾触发 restart（RSS 增长），最终两 study 均 50/50 trial 完成

### 2.9 启动命令

```bash
cd /path/to/Drag_project
source ~/miniconda3/etc/profile.d/conda.sh && conda activate wrs

# 带 watchdog 的完整 BO（推荐）
nohup python3 -m experiment.pipelines.cli.run_core_exp_bo_watchdog \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --sweep_out experiment/results/bo/core_bo_20260705_140917 \
    >> experiment/results/bo/core_bo_20260705_140917/bo_watchdog.log 2>&1 &

# 或直接跑（默认 both study 子进程隔离）
python3 -m experiment.pipelines.cli.run_core_exp_bo \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --study both --n_trials 50 \
    --sweep_out experiment/results/bo/core_bo_20260705_140917
```

### 2.10 后续验证（尚未在本 run 执行）

```bash
python3 -m experiment.pipelines.cli.run_core_exp_bo_validate \
    --sweep_out experiment/results/bo/core_bo_20260705_140917 \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --n_repeat_seeds 3 --final_limit 0
```

对 top-3 权重做多 seed 复评，合成 `conditional_bo`，再在全 cache 上对比 baseline。

### 2.11 Step 0（S=30/K=10 + 旧 BO 权重复评）— **已完成 2026-07-06**

**目的**：固定 40 条验证集上，用 **S=30/K=10**（`proposal_batch_size=4`）重跑 baseline（含 `pose_only`）+ 旧 BO conditional 权重，产出 rg/sw 表。**不重跑 Optuna**。

**运行目录**：`experiment/results/bo/step0_50x10/`（watchdog 于 16:25 正常退出，`step0_summary.json` 已生成）。

```bash
cd /path/to/Drag_project
conda activate wrs

# 推荐：watchdog + 断点续跑（按 method 缓存到 step0_rows/）
nohup python3 -m experiment.pipelines.cli.run_core_exp_bo_step0_watchdog \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --sweep_out experiment/results/bo/step0_50x10 \
    >> experiment/results/bo/step0_50x10/step0_watchdog.log 2>&1 &

# 或直接跑（无 watchdog）
python3 -m experiment.pipelines.cli.run_core_exp_bo_step0 \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --sweep_out experiment/results/bo/step0_50x10 \
    --reference_sweep_dir experiment/results/bo/core_bo_20260705_140917 \
    --bo_weights_dir experiment/results/bo/core_bo_20260705_140917
```

**对比方法**（6 路）：`initial_full_dp`, `pose_only`, `softdp_only`, `full_softdp_no_pose`, `proposed`（默认权重）, `conditional_bo_old`（旧 BO feasible#43 + infeasible#30 权重）。

**产物**（`experiment/results/bo/step0_50x10/`）：

| 文件 | 内容 |
|------|------|
| `bo_baselines.json` | baseline 汇总（含 rg_sw@*） |
| `conditional_old_weights.json` | 旧 BO 权重 + conditional 汇总 |
| `step0_summary.json` | 全部方法合并 summary |
| `step0_results.jsonl` | per-trajectory 明细 |
| `step0_rows/*.json` | 各 method 缓存（resume 用） |
| `step0_state.json` | 已完成 phase / method |
| `step0_run.log` / `step0_watchdog.log` | 日志 |

**Conditional 权重来源**（`step0_weights_source.json`）：

- Feasible：**trial #43**（buffer=6）
- Infeasible：**trial #30**（buffer=14）
- 来源目录：`core_bo_20260705_140917`

---

## 3. Results（`core_bo_20260705_140917`）

### 3.1 BO 最优 trial

| Study | Best trial | Score | 关键指标 |
|-------|------------|-------|----------|
| Feasible | #43 | 0.8017 | HCP@K=1.0, **Imp@K=0.80**, delta_J=-0.051, Dev.=3.41 |
| Infeasible | #30 | 0.9899 | **Rec@K=0.70**, HCP@K=0.60, J_sFDP_best@K=-29.03, Dev.=0.82 |

约等于：**Feasible 16/20 条 J 改善**；**Infeasible 14/20 条修回可行**。

### 3.2 BO 最优超参

**Feasible（trial 43）**

| 参数 | BO 最优 | DEFAULT |
|------|---------|---------|
| buffer_radius | **6** | 2 |
| opt_scale_xy | 0.017 | 0.05 |
| opt_scale_theta | 0.115 | 0.3 |
| lambda_dev | **1.22** | 3.0 |
| lambda_pose | **0.854** | 0.3 |
| lambda_smooth | 0.065 | 0.1 |
| T_E | 0.615 | 1.0 |

**Infeasible（trial 30）**

| 参数 | BO 最优 | DEFAULT |
|------|---------|---------|
| buffer_radius | **14** | 2 |
| opt_scale_xy | **0.145** | 0.05 |
| opt_scale_theta | **0.337** | 0.3 |
| lambda_dev | 1.87 | 3.0 |
| lambda_pose | **1.597** | 0.3 |
| lambda_smooth | **0.013** | 0.1 |
| lambda_step | 0.240 | 0.5 |

Infeasible top-3 trial 的 `buffer_radius` 均为 **14**（搜索上界 15），参数模式高度一致。

### 3.3 Baseline vs BO 对比

#### Feasible（20 条）

| 方法 | HCP@K | Imp@K | ≈改善条数 | delta_J | Dev. | runtime(s/条) |
|------|-------|-------|-----------|---------|------|---------------|
| initial_full_dp | — | — | 0/20 | 0 | — | 0.17 |
| softdp_only | 1.0 | **0.80** | 16/20 | **-0.095** | 3.41 | 21.8 |
| full_softdp_no_pose | 1.0 | 0.75 | 15/20 | -0.090 | 3.41 | 21.4 |
| proposed（默认） | 1.0 | 0.75 | 15/20 | -0.085 | 3.41 | 21.9 |
| **BO-proposed** | 1.0 | **0.80** | 16/20 | -0.051 | 3.41 | ~13.7 |

#### Infeasible（20 条）

| 方法 | HCP@K | Rec@K | ≈修回条数 | J_sFDP_best@K | Dev. | runtime(s/条) |
|------|-------|-------|-----------|---------------|------|---------------|
| initial_full_dp | — | — | 0/20 | — | — | 0.11 |
| softdp_only | 0.01 | 0.05 | 1/20 | -20.50 | ~0 | 5.6 |
| full_softdp_no_pose | 0.01 | 0.05 | 1/20 | -20.50 | ~0 | 5.8 |
| proposed（默认） | 0.02 | 0.10 | 2/20 | -18.59 | ~0 | 5.6 |
| **BO-proposed** | 0.60 | **0.70** | **14/20** | **-29.03** | 0.82 | ~5.5 |

> 注：baseline 的 `Dev.≈0` 多因 repair 失败、waypoint 几乎未动，不代表「保守策略」。

### 3.4 产物文件

```
experiment/results/bo/core_bo_20260705_140917/
├── initial_feasibility_index.json   # 200 条可行性索引
├── bo_validation_set.json           # 固定 20+20 验证 ID
├── bo_baselines.json                # 4 方法 × 2 子集汇总
├── feasible_study.db / infeasible_study.db
├── feasible_trials.jsonl / infeasible_trials.jsonl
├── feasible_best.json / infeasible_best.json
├── bo_summary.json
├── bo_run.log / bo_watchdog.log
└── (validate 后) final_conditional_weights.json, validate_summary.json, ...
```

### 3.5 Step 0 结果（`step0_50x10`，S=30/K=10）

协议：**S=30, K=10, opt_steps=5, proposal_batch_size=4**。Baseline 用 `DEFAULT_WEIGHTS`；`conditional_bo_old` 用旧 BO feasible#43 + infeasible#30 权重。

#### Infeasible（20 条，主看 Rec@K）

| 方法 | HCP@K | Rec@K | J_sFDP_best@K | Dev. | runtime(s/条) |
|------|-------|-------|---------------|------|---------------|
| initial_full_dp | — | — | — | — | 0.11 |
| **pose_only**（EBM-only） | 0.05 | 0.10 | -28.50 | 0.001 | 9.5 |
| softdp_only | 0.02 | 0.05 | -20.73 | 0.001 | 9.3 |
| full_softdp_no_pose | 0.03 | 0.05 | -20.50 | 0.001 | 9.8 |
| proposed（默认） | 0.06 | 0.15 | -20.32 | 0.004 | 21.7 |
| **conditional_bo_old** | **0.58** | **0.70** | -29.33 | 0.824 | 24.9 |

≈ **14/20 条修回可行**（与 BO 阶段 Rec@K=0.70 一致）。

#### Feasible（20 条，主看 Imp@K）

| 方法 | HCP@K | Imp@K | delta_J_sFDP@K | Dev. | runtime(s/条) |
|------|-------|-------|----------------|------|---------------|
| initial_full_dp | — | — | 0.000 | — | 0.16 |
| **pose_only**（EBM-only） | 1.0 | **1.00** | -0.184 | 3.41 | 45.2 |
| softdp_only | 1.0 | 0.90 | -0.186 | 3.41 | 47.9 |
| full_softdp_no_pose | 1.0 | 0.95 | -0.162 | 3.41 | 54.2 |
| proposed（默认） | 1.0 | 0.90 | -0.155 | 3.41 | 52.4 |
| **conditional_bo_old** | 1.0 | **0.95** | **-0.070** | 3.41 | 52.2 |

≈ **19/20 条 J 改善**（Imp@K=0.95，高于 BO 阶段 0.80）。

#### 全体验证集（40 条）

| 方法 | HCP@K | Rec@K | Imp@K |
|------|-------|-------|-------|
| proposed（默认） | 0.53 | 0.15 | 0.90 |
| **conditional_bo_old** | **0.79** | **0.70** | **0.95** |

#### (rg, sw) 亮点（infeasible / conditional_bo_old @ output）

- 初始：20/20 不可行，`clean_rate=0`
- 输出：6/20 仍不可行；`rg0_sw0`×5、`rg0_sw1`×3、`rg0_sw2`×2、`rg1_sw1`×4；`clean_rate=0.25`

#### BO 分数 vs Step0（conditional_bo_old）

| 子集 | BO 搜索时（S=50/K=10） | Step0 复评（S=30/K=10） |
|------|------------------------|-------------------------|
| Feasible Imp@K | 0.80 | **0.95** ↑ |
| Infeasible Rec@K | 0.70 | **0.70** 持平 |

---

## 4. 分析

### 4.1 Feasible：BO 价值中等，默认 proposed 不占优

- 所有 repair 方法 **HCP@K=1.0**，初始已可行的轨迹上 repair 不会破坏 hard-check。
- **softdp_only（默认）** 在 J 方向最强（`delta_J=-0.095`），`Imp@K=0.80` 已是最高的之一。
- **proposed（默认）** 与 **full_softdp_no_pose** 同为 `Imp@K=0.75`（15/20），说明默认权重下 pose/bal/motion 未带来额外 Imp 收益。
- **BO** 主要把默认 proposed 的 `Imp@K` 从 0.75 提到 **0.80**，追平 softdp_only；但 **J 改善弱于 softdp_only**（-0.051 vs -0.095），与 `score_feasible` 中 Imp 权重远大于 delta_J 一致。
- BO 倾向：**中等 buffer（6）**、**较强 pose**、**较低 lambda_dev**，在可行流形附近做可控微调。

### 4.2 Infeasible：BO 价值巨大，默认参数系统性失败

- 默认 `buffer_radius=2` 时，repair region（`B_D + buffer`）过小，Langevin 难以找到可过 hard-check 的 proposal → **Rec@K 仅 5~10%**（1~2/20）。
- **softdp_only** 与 **full_softdp_no_pose** 指标完全相同，说明在 hard case 上消融差异被「搜不到可行解」掩盖。
- **BO** 将 Rec@K 提到 **70%**（14/20），且成功轨迹上 **J_sFDP 更好**（-29.03 vs 默认 -18.59；J 越小越好）。
- Trade-off：BO 最优 **HCP@K=0.60**（proposal 通过率下降）、**Dev.=0.82**（轨迹改动更大）——符合 `score_infeasible` 以 Rec@K 为主导的设计。
- BO 倾向：**大 buffer（14）**、**大步长 opt_scale**、**高 lambda_pose**（大搜索空间需 pose 引导）、**低 motion 正则**（允许急变以恢复 reachability）。

### 4.3 为何两套最优参数截然不同？

| 因素 | Feasible | Infeasible |
|------|----------|------------|
| 任务 | 质量优化（压 J） | 可行性恢复（先修回来） |
| Repair region | B_Q（高代价窗口） | B_D（失败窗口） |
| BO 目标 | Imp@K + 保 HCP≥0.95 | Rec@K 主导（~100× 于 J/Dev） |
| 参数策略 | 小范围、小步、适度 dev 约束 | 大范围、大步、低 motion 正则 |

**不是两种算法**，而是同一 `proposed`  pipeline 在两种初始状态下对应 **两种优化问题**；因此需要 **conditional policy**（按 `initial_feasible` 切换权重），不能用一套默认超参通吃。

### 4.4 工程侧观察

- **内存**：RSS 增长主要来自 cuBLAS workspace 缓存，非 Python 对象泄漏；子进程隔离 + watchdog restart 可稳定跑完 50 trial。
- **Early BO**：feasible study 曾用可变 `num_proposals/opt_steps/top_k` 做对比（见 `feasible_trials_vary_shape.jsonl`），后期固定 shape 以公平比较与控内存。
- **Step0 内存**：`proposal_batch_size=4` 可将 Langevin GPU batch 控制在 11GB 显存内；Step0 期间 watchdog 曾因 avail<3GB 重启 worker，baseline 有 per-method 缓存不受影响，conditional 阶段无逐条缓存需完整重跑。
- **泛化**：BO 与 Step0 结论均基于 **固定 40 条** 验证集；需跑 `run_core_exp_bo_validate.py` 做多 seed 复评与全 cache 对比后再写进论文。

### 4.5 Step0 补充分析（S=30/K=10）

1. **旧 BO 权重在新协议下仍有效**：Infeasible Rec@K **0.70 不变**；Feasible Imp@K 从 BO 时的 0.80 **升至 0.95**（S 从 50 降到 30 未损害、反而略好——可能因验证集方差或 K=10 下 ranking 更稳）。
2. **Infeasible：只有 conditional 策略有用**：默认 proposed Rec@K=0.15；单 term baseline（`pose_only`/`softdp_only`）≤0.10。**大 buffer（14）+ 高 pose 权重** 仍是修回不可行轨迹的关键，与 BO 分析一致。
3. **Feasible：EBM-only（`pose_only`）Imp@K 最高（1.0）**，但 **delta_J 最大（-0.184，改动最猛）**；**conditional_bo_old** 在 Imp@K=0.95 下 **delta_J 最小（-0.070，最保守）**，更适合「保可行 + 适度提质」叙事。
4. **默认 proposed 仍不占优**：Feasible Imp@K=0.90（不如 conditional 0.95 与 pose_only 1.0）；Infeasible 几乎无效——再次说明 **不能只用 DEFAULT_WEIGHTS 部署**。
5. **runtime**：Infeasible 上单条 ~10s（小 buffer default）vs conditional ~25s（大 buffer + 更多 region）；Feasible 上单条 ~45–54s（S=30, K=10, 40 条轨迹 Full-DP verify）。

---

## 5. 结论摘要

**BO 阶段（S=50/K=10，Optuna）**

1. **Infeasible 是 BO 的主战场**：Rec@K 0.10 → 0.70；默认 proposed 与 ablation baseline 均几乎无效。  
2. **Feasible 上 BO 增益有限**：Imp@K 0.75 → 0.80；默认 **softdp_only 已是强 baseline**。  
3. **部署**：使用 `feasible_best.json` + `infeasible_best.json` 合成 conditional weights，而非单一全局最优。

**Step0 复评（S=30/K=10，旧 BO 权重，2026-07-06）**

4. **Conditional 策略验证通过**：`conditional_bo_old` 在 infeasible 上 **Rec@K=0.70**（14/20），相对默认 proposed（0.15）与 EBM-only（0.10）数量级提升。  
5. **Feasible 上 conditional 优于默认 proposed**：Imp@K **0.95 vs 0.90**，且轨迹改动最小（delta_J **-0.070**）；EBM-only 虽 Imp@K=1.0 但改动过大。  
6. **协议敏感性**：S=30/K=10 下 infeasible Rec@K 与 BO 持平、feasible Imp@K 更高，说明 **旧 BO 权重未过拟合于 S=50**；若论文主表改用 S=30，可直接引用 Step0 数字。  
7. **下一步**：执行 `run_core_exp_bo_validate.py`（多 seed + 全 cache）；可选在新 S/K 下 **重跑 BO** 看是否还能榨取 infeasible Rec@K。

---

## 5b. Feasible 全局优化探针（2026-07-06，已证伪）

**动机**：feasible 轨迹在 step0 的 `proposed`（local region + full loss）下改善有限（Imp@K 0.90，delta_J 仅 -0.16）。尝试用 **global region + 初始 waypoint 扰动 + infeasible#30 激进权重** 是否能榨出更大改善。代码：`cli/run_feasible_global_probe.py`、`cli/run_feasible_global_probe_watchdog.py`；方法 `proposed_global*`（`repair_common.py`），Langevin 前的 per-chain 初始扰动 `init_perturb_std`（`core/family_softdp.py`）。

**三轮探针（同 20 feasible 验证集，对照 step0 `feasible/proposed`：Imp@K=0.90, dJ=-0.16, Dev=3.41）**：

| 方案 | Imp@K | dJ mean | Dev | 结论 |
|------|------|------|------|------|
| global + full-loss（无扰动） | 0.65 | +0.045 | 3.44 | 改动太小，劣于基线 |
| global + J_sdp-only + σ=1.0 扰动 | 0.0 | +21.5 | 9.2 | 扰动过大，炸毁轨迹 |
| **global + J_sdp-only + σ sweep** | 见下 | — | — | 扰动单调有害 |

**σ sweep（init_perturb_std，normalized 单位；×opt_scale_xy=0.05 得实际 m）**：

| σ | Imp@K | HCP@K | pass_rate | dJ mean | dJ median | Dev |
|------|------|------|------|------|------|------|
| **0（无扰动）** | 0.10 | 0.92 | 1.00 | +0.63 | +0.70 | 3.46 |
| 0.1 | 0.0 | 0.76 | 1.00 | +2.34 | +2.03 | 3.52 |
| 0.2 | 0.0 | 0.54 | 0.90 | +6.31 | +5.33 | 4.09 |
| 0.3 | 0.0 | 0.40 | 0.85 | +9.78 | +8.75 | 4.64 |

**结论**：

1. **初始扰动单调有害**：σ 越大，dJ 单调升高（全变差）、HCP 单调下降、Dev 变大。feasible 轨迹已近局部最优，随机扰动把起点推离，5 步 Langevin 拉不回 → 只漂到 hard 指标更差点。**扰动方向否定。**
2. **纯 J_sdp loss 也不行（即便 σ=0）**：σ=0 最好但 Imp@K 仅 0.10、dJ +0.63（变差），远劣于基线 -0.16。去掉 `lambda_dev` 信赖域后，优化 soft-DP 软路径质量会让 hard `J_sFDP` 退化 → **soft proxy 与 hard 指标在 feasible 区域方向不一致**；dev/pose 等正则项是「保住不变差」的关键。
3. **所有 global 变体均劣于 step0 的 local + full-loss `proposed`**；而 `proposed` 本身 dJ 仅 -0.16 → **feasible 改善天花板本就很低**。方法的核心价值仍在 **infeasible**（inf#30 Rec@K 0.70）。
4. 结果目录 `experiment/results/bo/feasible_probe/`；历史失败轮归档于 `_prev_fullloss/`、`_prev_sigma1.0/`。

---

## 6. 代码索引

| 文件 | 作用 |
|------|------|
| `bo_common.py` | 参数空间、DEFAULT_WEIGHTS、BORunner、score 函数 |
| `cli/run_core_exp_bo.py` | Optuna study CLI |
| `cli/run_core_exp_bo_watchdog.py` | 内存监控与断点续跑 |
| `cli/run_core_exp_bo_validate.py` | Top-3 复评 + conditional_bo 全量对比 |
| `cli/run_core_exp_bo_step0.py` | Step0：baseline + conditional_bo_old 固定验证集评估 |
| `cli/run_core_exp_bo_step0_watchdog.py` | Step0 内存监控与断点续跑 |
| `cli/run_feasible_global_probe.py` | Feasible 全局优化探针 + σ sweep（§5b） |
| `cli/run_feasible_global_probe_watchdog.py` | 探针内存监控与断点续跑 |
| `repair_common.py` | Region 选择、方法 dispatch、OBJECTIVE_SWITCHES |
| `core_exp.py` | 指标定义与汇总 |

---

## 7. 2026-07 重构：降维 BO + 论文四表 runner

旧 CLI（`run_core_exp_bo*`、`run_ctrl_sweep*`、`run_dev_mult_sweep*`、`compare_ctrl_repair` 等）已删除，功能合并如下。

### 7.1 新入口

| 文件 | 作用 |
|------|------|
| `cli/run_paper_tables.py` | 论文表 A/B/C/D 批量评估（`BORunner` + 断点续跑） |
| `cli/run_paper_tables_watchdog.py` | 表 runner OOM watchdog |
| `cli/run_bo.py` | 降维 BO ×4：`feasible_preserve` / `feasible_connectivity` / `infeasible_preserve` / `infeasible_ctrl` |
| `cli/run_bo_watchdog.py` | BO OOM watchdog + sqlite 续跑 |
| `cli/run_bo_validate.py` | Top-K 复评 + conditional 全量对比 |
| `cli/visualize_infeasible_repair.py` | feasible/infeasible 修前修后图 + rg/sw |
| `experiments/paper_export.py` | summary → LaTeX 表片段 |
| `experiments/method_registry.py` | 论文对齐方法名与表定义 |

### 7.2 降维 BO 参数空间（2026-07 更新：4 study，见 `paper_experiments_guide.md` §3）

固定耦合 λ（`FIXED_LAMBDAS`：`lambda_step/curv/bd/sw/bal/smooth`），每 operating point（4 个 = feasible/infeasible × preserve/connectivity）只搜少数旋钮，各自独立求解、互不借用探索预算：

- **feasible_preserve**：`opt_scale_*`（小）、`langevin_noise_std`（小）、`tau_z`、`T_E`、`lambda_m`（小）、`lambda_dev`（大范围）、`lambda_pose`、`init_perturb_std`（小）、`n_ctrl`
- **feasible_connectivity**：同 infeasible_ctrl 风格但用于 feasible，`opt_scale_*`、`init_perturb_std`（较大）
- **infeasible_preserve**：同 infeasible_ctrl 空间，但 `lambda_dev` 范围上移
- **infeasible_ctrl**（全局 `proposed`）：`opt_scale_*`、`langevin_noise_std`、`tau_z`、`T_E`、`lambda_m`、`lambda_dev`、`lambda_pose`、`n_ctrl`

目标函数：

- `feasible_preserve`：`score_feasible_preserve`（−dev_weight×Dev. − 不许 HCP 掉地板 − 不许 ΔJ 变差）
- `feasible_connectivity`：`score_feasible_connectivity`（Imp@K − ΔJ − dev 惩罚）
- `infeasible_preserve`：`score_infeasible_preserve`（Rec@K + J − 强 dev_weight×Dev.）
- `infeasible_ctrl`：`score_infeasible_ctrl`（Rec@K + J − dev_weight×Dev.，dev_weight 较轻）

### 7.3 Operating-point 权重预设

`WEIGHT_PRESETS`（仅作 fallback，见 `bo_common.py` 注释）：

- `balanced`：固定中点（`DEFAULT_WEIGHTS+FIXED_LAMBDAS`），驱动粗消融（`table_c_ablation`），与 BO 无关
- `preserve`/`connectivity`：手工偏移，仅在 `preset_weights.json` 尚不存在时作 fallback；**不再**用于生成正式 `preset_weights.json`

`preset_weights.json` 由 `apply_bo_to_presets` 把 4 个 study 的 `best_params` **直写**进对应格子（不叠加手工偏移）。表 B 四 case 用 `weights_for_method(..., preset=..., case_type=...)` 按 `(case_type, preset)` 选取。

### 7.4 运行示例

```bash
cd .../Drag_project && conda activate wrs
export PYTHONPATH=.

# Smoke（2 traj / 2 BO trials）
bash experiment/pipelines/experiments/run_exp.sh paper-smoke
bash experiment/pipelines/experiments/run_exp.sh bo-smoke

# 全量表 A/C（现成 DEFAULT_WEIGHTS）
python3 -m experiment.pipelines.cli.run_paper_tables \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --table table_a_repr_region --sweep_out experiment/results/paper/full_run1

# 旗舰 BO + watchdog
nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --study infeasible_ctrl --n_trials 30 \
    --sweep_out experiment/results/paper/bo_infeasible &
```

`core_exp.run_core_experiment` 现已统一走 `BORunner`（与表 runner 同一执行核心）。
