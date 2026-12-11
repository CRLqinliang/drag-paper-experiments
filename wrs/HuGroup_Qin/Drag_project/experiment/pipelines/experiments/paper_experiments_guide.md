# 论文实验速查（Drag / EBM–SoftDP）

> **协议状态（`j_shgdp_v1`）**：当前 `paper/main.tex` 的核心算法（校准 EBM cost、
> 两阶段 SoftDP、固定模板宇宙 all-path `J_shgdp`、二元 lex selection、BO 目标、
> Exp1/Exp2 指标聚合、单次 resample 的可微 B-spline）已在
> [`experiment/protocol_v2`](../../protocol_v2/README.md) 中重新实现并有
> 52 个 toy/brute-force 测试全部通过（`PYTHONPATH=. python3 -m
> experiment.protocol_v2.run_all_tests`，不需要 GPU/机器人）。
>
> **仍待迁移**：`bo_common.py` / `repair_common.py` / `consistency.py` /
> `core_exp.py` 这些真正调用 WRS 机器人 IK/碰撞检测、跑 Optuna、生成
> proposal pool 的编排脚本，目前仍是旧协议实现（raw-energy 一阶段 SoftDP +
> `C_min` 三元 lex selection），**尚未**接到 `protocol_v2`。旧的 EBM
> checkpoint、训练/验证 npz、BO 历史结果已按计划删除（见
> `experiment/results/_cleanup_manifest/`），所以下面的具体运行步骤在
> 迁移完成、EBM 按 pose-region split 重新校准之前**无法产出新协议的论文数字**。
> 本节保留作为旧编排流程的参考，迁移时的对应关系见 `protocol_v2/README.md`
> 的 "What still requires a live GPU + WRS robot environment"。

**主线**：Exp1（一致性）→ Exp2（4-case BO + 定性图）→ 附录消融；Exp3/4/5 泛化实验代码已就绪，**默认不运行**。

```
Exp1 一致性  →  BO×4  →  四-case 定量表  →  定性 5+5 图  →  [附录] 消融
                                                      ↘
                                              Exp3/4/5（代码 only）
```

> 术语：论文用 **HG-DP** 与 **J_shgdp**（fixed-template-universe 的 all-path soft score，
> 见 `protocol_v2/hgdp.py`）。代码历史名 `J_sFDP`/`J_sHGDP`/`C_min`+top-P `J_hg` 均为旧协议，
> 不再等价于当前论文定义，仅供旧结果对照。

---

## 0. 公共前提

| 项 | 值 |
|----|-----|
| Base config | `experiment/pipelines/pipeline_configs/core_exp.example.json` |
| EBM checkpoint (bottle) | `family_aware_ebm/checkpoints/family_aware_ebm/best.pt` |
| 全量 cache | `experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl` |
| 评测集 | `build_dataset.py` → `dataset/eval_set.json`（100+100；smoke 2+2） |
| 协议 | S=30 / K_p=10 / opt_steps=5 / H=2 / phase=single |

```bash
./experiment/pipelines/experiments/run_exp.sh build-dataset-full
```

---

## 1. Exp1 · 可微 ranking 组合 vs `J_sHGDP`（一致性）

- **证明**：`J_sdp` / `J_pose` / `J_bal` 哪组组合与不可微 **J_sHGDP** 最一致（ρ/κ/Enrich），不是声称单项最优。
- **对照**：Random / `J_pose` / `J_SDP` / `J_bal` / `J_SDP+J_pose` / `J_SDP+J_pose+J_bal`（z-matched）
- **固定 convention**：`EXP1_SOFTDP_CONVENTION` ≡ `(μ_rg, μ_sw, τ_F)`；**禁止**用 BO λ 打 Exp1 表
- **论文表**：`tab:surrogate_verifier_exp`

```bash
./experiment/pipelines/experiments/run_exp.sh exp1-full
```

产物：`experiment/results/paper/exp1_consistency/`

---

## 2. Exp2 · 四-case BO + 展示

### 2a. BO ×4（求 anchor 权重）

| study | 主导目标 |
|---|---|
| `feasible_preserve` | 最小化 Dev；HCP 地板；ΔJ 不恶化 |
| `feasible_connectivity` | 最大化 Imp / 更优 ΔJ |
| `infeasible_preserve` | Rec 优先 + 强 Dev 惩罚 |
| `infeasible_ctrl` | Rec 优先 + 更优 J，弱 Dev |

**规模**：每 study **30 trials × 30 traj**（`--max_traj 30`，从 eval_set 各组取前 30）。四-case 定量表仍用完整 100+100。

**BO 搜索加速（只影响 trial 打分，不影响最终产物）**：
- BO trial 内部 `top_k_proposals` 从论文主协议的 10 降到 **5**（`bo_common.BO_SEARCH_TOP_K_PROPOSALS`），只在 `sample_weights()`（BO objective 用）生效；`merge_weights()`/`apply_bo_to_presets`/四-case表/定性图/消融仍固定用 K=10。
- BO trial 每条轨迹验证到 **2 个 pass 候选**就提前跳出 Top-K 验证循环（`run_bo.BO_EARLY_STOP_AFTER_N_PASSED`），同样只作用于 BO objective 路径（通过 `run_on_set(..., early_stop_after_n_passed=...)` 显式传入）。
- **Sensitivity 分析已移除**（`run_bo.py` 不再有 `--sensitivity`/`run_sensitivity`）：它只是诊断 BO best 权重周围的鲁棒性，不进任何论文表/图，也不参与 `bo_done` 门禁，去掉后 BO 主线可以更快推进到四-case 表。

```bash
./experiment/pipelines/experiments/run_exp.sh bo-feasible-preserve
./experiment/pipelines/experiments/run_exp.sh bo-feasible-conn
./experiment/pipelines/experiments/run_exp.sh bo-infeasible-preserve
./experiment/pipelines/experiments/run_exp.sh bo-infeasible
./experiment/pipelines/experiments/run_exp.sh apply-presets   # → preset_weights.json
```

### 2b. 四-case 定量表（完整 eval_set 100+100）

```bash
python3 -m experiment.pipelines.cli.run_paper_tables_watchdog \
  --table table_b_four_case \
  --preset_weights_path experiment/results/paper/dataset/preset_weights.json \
  --sweep_out experiment/results/paper/full_run1 ...
```

论文表：`tab:four_case_exp`

### 2c. 定性图（固定 5 feasible + 5 infeasible，同轨迹 preserve vs connectivity）

- 轨迹 ID：`dataset/qualitative_ids.json`（若无则取 `eval_set.json` 前 5+5）
- 读 `preset_weights.json` 四个 BO anchor
- 输出：`figures/qualitative_cases/qualitative_feasible.png` / `qualitative_infeasible.png`

```bash
./experiment/pipelines/experiments/run_exp.sh qualitative
```

---

## 3. 附录 · Objective Ablation（非主线，固定权重）

- 固定 `DEFAULT_WEIGHTS + FIXED_LAMBDAS`（BO 无关）
- 论文位置：Appendix `tab:ablation_exp`

```bash
./experiment/pipelines/experiments/run_exp.sh appendix-ablation
```

---

## 4. Exp3 · 不同 object（代码就绪，默认不跑）

- **每物体各训一个 EBM**（`weights_mode=per_setting`）
- 设置文件：`pipeline_configs/generalization/exp3_objects.json`
- 物体：bottle / mug / bowl / pitcher / power_drill

```bash
# 默认 --dry_run，只打印计划命令
./experiment/pipelines/experiments/run_exp.sh exp3-objects

# 真正执行时去掉 run_exp.sh 里的 --dry_run，或：
python3 -m experiment.pipelines.cli.run_generalization \
  --settings experiment/pipelines/pipeline_configs/generalization/exp3_objects.json \
  --sweep_out experiment/results/paper/gen_exp3 \
  --weights_mode per_setting
```

---

## 5. Exp4 · Unseen grasp poses（代码就绪，默认不跑）

- 同 bottle mesh + bottle EBM；held-out grasp pickle（109/352 等）
- `weights_mode=zeroshot_bottle`（复用 bottle `preset_weights.json`）

```bash
./experiment/pipelines/experiments/run_exp.sh exp4-unseen-grasps
```

---

## 6. Exp5 · Grasp 数量变化（代码就绪，默认不跑；**建议先做**）

- 从 `bottle_grasp_57` **子采样** `{15,30,45,57}`（全部 EBM 见过；>57 归 Exp4）
- `weights_mode=zeroshot_bottle`

```bash
./experiment/pipelines/experiments/run_exp.sh exp5-grasp-counts
```

产物：`gen_exp5/generalization_master.json` + `exp5_grasp_count_curve.png`

---

## 7. 执行顺序（orchestrator）

```
Exp1 → BO×4（串行，单 GPU 一次只跑一个 study）+ apply_presets → 四-case 表 → 定性 5+5 → [附录] 消融
```

BO 四个 anchor 按顺序依次跑：`feasible_preserve` → `feasible_connectivity` → `infeasible_preserve` → `infeasible_ctrl`。前一个 study 写出有效 `*_best.json` 后，orchestrator 才启动下一个，避免多路 BO 抢显存 OOM。

```bash
nohup bash experiment/pipelines/experiments/pipeline_orchestrator.sh \
  >> experiment/results/paper/pipeline_orchestrator.log 2>&1 &
```

Exp3/4/5 **不在 orchestrator 中**，需手动去掉 `--dry_run` 后执行。

---

## 8. Ranking vs optimization（禁止混用）

| | Exp1 | BO / Exp2 |
|---|---|---|
| SoftDP λ | 固定 convention | BO 可搜 |
| 主张 | 哪组 item 对齐 J_sHGDP | repair 质量 + 可调控 |

---

## 9. 论文表 ↔ CLI

| 论文表 | CLI |
|--------|-----|
| `tab:surrogate_verifier_exp` | `run_consistency` |
| `tab:four_case_exp` | `run_paper_tables --table table_b_four_case` |
| 定性 preserve/connectivity 图 | `run_qualitative_cases` |
| `tab:ablation_exp`（附录） | `run_paper_tables --table table_c_ablation` |
| `tab:exp3_objects` | `run_generalization` + exp3_objects.json |
| `tab:exp4_unseen_grasps` | `run_generalization` + exp4_unseen_grasps.json |
| `fig:exp5_grasp_counts` | `run_generalization` + exp5_grasp_counts.json |
