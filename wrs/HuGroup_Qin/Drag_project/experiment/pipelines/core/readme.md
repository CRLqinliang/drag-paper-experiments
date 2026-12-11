# Core Experiment: EBM-SoftDP + Full-DP Verification

本文档记录当前 `experiment/pipelines/core/` 和 `experiment/pipelines/experiments/core_exp.py` 使用的数学模型与 core 实验协议。代码目标是对齐 `paper/main.tex` 中的 hard-graph-guided local repair：学习模型只负责生成和排序 proposals，最终可行性与指标都由 Full-DP hard check 决定。

## 1. 符号

一条输入轨迹为

```math
\tau^0 = \{p_0^0,\dots,p_L^0\}, \qquad p_l \in SE(2).
```

每个 waypoint 的隐变量是 grasp 与 IK-family：

```math
s_l = (k_l, \beta_l),
```

其中 `k` 是 grasp id，`\beta` 是 IK family token。Family-aware EBM 给出 pose-domain energy：

```math
E_\phi(p_l, g_k, \beta).
```

低 energy 表示该 pose 更可能属于某个可行 grasp-family domain。

## 2. Full-Trajectory Soft-DP

对整条轨迹构造 latent sequence cost：

```math
C_{\rm all}(\tau,\mathbf{s})
=
\sum_{l=0}^{L} E_\phi(p_l,g_{k_l},\beta_l)
+ \lambda_{\rm rg}\sum_{l=1}^{L}\mathbf{1}[k_l\ne k_{l-1}]
+ \lambda_{\rm sw}\sum_{l=1}^{L}\mathbf{1}[\beta_l\ne \beta_{l-1}].
```

Soft-DP 对所有 hidden mode sequence 做 soft-min：

```math
J_{\rm SDP}^{\rm all}(\tau)
=
-\tau_z
\log
\sum_{\mathbf{s}}
\exp\left(-C_{\rm all}(\tau,\mathbf{s})/\tau_z\right).
```

代码位置：

- `family_softdp_fast(...)`
- `compute_family_aware_energy_matrix(...)`
- `run_inner_family_softdp_optimization(...)`

`regional_softdp` ablation 会把 Soft-DP scope 限制在 repair region `R`；`proposed` 使用 full trajectory scope。

## 3. Pose Score 与区域项

每个 waypoint 的 marginal pose score 为

```math
Q_{\rm pose}(l)
=
-\alpha
\log
\sum_{k,\beta}
\exp\left(-E_\phi(p_l,g_k,\beta)/\alpha\right).
```

repair region `R` 来自 initial Full-DP diagnostics：

```math
R =
\begin{cases}
\mathrm{Buffer}(B_D, r_b), & \tau^0 \text{ initially infeasible},\\
\mathrm{Buffer}(B_Q, r_b), & \tau^0 \text{ initially feasible}.
\end{cases}
```

当前实现只更新 `R` 内的 interior waypoints，endpoint 固定。

局部 pose repair 项：

```math
J_{\rm pose}^{R}(\tau)=\sum_{l\in R}Q_{\rm pose}(l).
```

全局 bottleneck balance 项：

```math
J_{\rm bal}^{\rm all}(\tau)
=
\sum_{l=0}^{L-1}
\left(Q_{\rm pose}(l)-Q_{\rm pose}(l+1)\right)^2.
```

## 4. Motion Regularizers

令 `R+ = Buffer(R, 1)`。当前实现使用 buffered region 上的几何正则：

```math
J_{\rm smooth}^{R^+}(\tau)
=
\sum_{l\in R^+}\|p_{l+1}\ominus p_l\|^2,
```

```math
J_{\rm step}^{R^+}(\tau)
=
\sum_{l\in R^+}
\mathrm{softplus}
\left(
\frac{\|p_{l+1}\ominus p_l\|-\delta_{\max}}{\sigma_{\rm step}}
\right),
```

```math
J_{\rm curv}^{R^+}(\tau)
=
\sum_{l\in R^+}
\|(p_{l+1}\ominus p_l)-(p_l\ominus p_{l-1})\|^2.
```

边界项 `J_bd^R` 惩罚 repair region 与固定 prefix/suffix 的连接处跳变过大。

## 5. Proposal Objective

当前 core 方法使用的 learned proposal objective 是：

```math
J_{\rm prop}^{R}(\tau)
=
\lambda_{\rm ebm}J_{\rm SDP}^{\rm scope}(\tau)
+\lambda_{\rm pose}J_{\rm pose}^{R}(\tau)
+\lambda_{\rm bal}J_{\rm bal}^{\rm all}(\tau)
+\lambda_{\rm dev}\|\tau_R-\tau_R^0\|^2
+\lambda_{\rm smth}J_{\rm smooth}^{R^+}(\tau)
+\lambda_{\rm step}J_{\rm step}^{R^+}(\tau)
+\lambda_{\rm curv}J_{\rm curv}^{R^+}(\tau)
+\lambda_{\rm bd}J_{\rm bd}^{R}(\tau).
```

`J_prop^R` 只用于 Langevin proposal 生成和 learned Top-K 排序，不作为可行性证明。

## 6. Langevin Proposals 与 Top-K Hard Check

对每条 trajectory 和每个 method：

1. 先运行 initial Full-DP，得到 `B_D` 或 `B_Q`。
2. 选择 repair region `R`。
3. 生成 `S = num_proposals` 个 Langevin proposals。
4. 按 `proposal_objective_final` 从小到大排序。
5. 只取 `K = top_k_proposals` 个 proposals 做 WRS IK + Full-DP hard check。
6. 从 hard-check-passed subset `Psi_K^+` 中选 `J_sFDP` 最小的 proposal 作为 best passed proposal。

Hard check 当前仍使用 full `_dp_full_syn()`，后续可替换为 local incremental graph update。

## 7. Ablation Methods

当前 `CORE_REPAIR_METHODS`：

- `initial_full_dp`: no-op baseline，只跑 initial Full-DP。
- `pose_only`: 只用 `J_pose^R + J_dev`，没有 SoftDP、没有 bal/motion 正则，最干净的 pose-only 对照。
- `softdp_only`: 只用 `J_SDP^all + J_dev`，没有 pose/bal/motion 正则，最干净的 SoftDP-only 对照。
- `regularized_pose`（原 `ebm_only`）: 不用 Soft-DP，但仍保留 `J_pose^R + J_bal + motion 正则 + J_dev`，注意它不是裸 EBM，是"带正则的 pose objective"。
- `regional_softdp`: Soft-DP 只在 `R` 上计算。
- `full_softdp_no_pose`: 去掉 `J_pose^R`。
- `full_softdp_no_bal`: 去掉 `J_bal^all`。
- `full_softdp_no_motion_reg`: 去掉 `J_smooth^{R+}`, `J_step^{R+}`, `J_curv^{R+}`，保留 dev 和 boundary。
- `proposed`: 完整 objective。

方法配置在 `repair_common.py` 的 `OBJECTIVE_SWITCHES`。

## 8. Core Metrics

Top-K hard-check pass rate：

```math
\mathrm{HCP@}K
=
\frac{1}{N}
\sum_{n=1}^{N}
\frac{|\Psi_{K,n}^{+}|}{K}.
```

对 initially infeasible trajectories：

```math
\mathrm{Rec@}K
=
\frac{1}{|\mathcal{D}_{\rm infeas}|}
\sum_{\tau^0\in \mathcal{D}_{\rm infeas}}
\mathbf{1}[|\Psi_K^+|>0],
```

```math
J_{\rm sFDP}^{\rm best@K}
=
\min_{\hat{\tau}\in\Psi_K^+}
J_{\rm sFDP}(\hat{\tau}).
```

对 initially feasible trajectories：

```math
\mathrm{Imp@}K
=
\frac{1}{|\mathcal{D}_{\rm feas}|}
\sum_{\tau^0\in \mathcal{D}_{\rm feas}}
\mathbf{1}\left[
\exists \hat{\tau}\in\Psi_K^+,
J_{\rm sFDP}(\hat{\tau}) < J_{\rm sFDP}(\tau^0)
\right],
```

```math
\Delta J_{\rm sFDP}^{\rm best@K}
=
\min_{\hat{\tau}\in\Psi_K^+}J_{\rm sFDP}(\hat{\tau})
- J_{\rm sFDP}(\tau^0).
```

Deviation：

```math
\mathrm{Dev.}=\|\hat{\tau}^{\dagger}-\tau^0\|^2,
```

其中 `tau^\dagger` 是 hard-check-passed proposals 中 `J_sFDP` 最小的一个。

## 9. 运行 Smoke

必须使用 `wrs` conda 环境：

```bash
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wrs
python3 -m experiment.pipelines.cli.run_core_exp \
  --config experiment/pipelines/pipeline_configs/core_exp.example.json \
  --precomputed experiment/trajectory_cache/data/bspline_simple_smoke_bottle_57.pkl \
  --max_traj 4 \
  --num_proposals 3 \
  --top_k_proposals 2 \
  --inner_steps 5 \
  --methods initial_full_dp,pose_only,softdp_only,proposed
```

完整 ablation smoke：

```bash
python3 -m experiment.pipelines.cli.run_core_exp \
  --config experiment/pipelines/pipeline_configs/core_exp.example.json \
  --precomputed experiment/trajectory_cache/data/bspline_simple_smoke_bottle_57.pkl \
  --max_traj 3 \
  --num_proposals 2 \
  --top_k_proposals 1 \
  --inner_steps 3 \
  --methods initial_full_dp,pose_only,softdp_only,regularized_pose,regional_softdp,full_softdp_no_pose,full_softdp_no_bal,full_softdp_no_motion_reg,proposed
```
