# protocol_v2 (`j_shgdp_v1`)

Implementation of the CURRENT `paper/main.tex` method, per the
`paper-method-alignment` plan. This package is a from-scratch rewrite of
the proposal surrogate (two-stage EBM-SoftDP), the hard verifier
(phase-expanded HG-DP with a fixed template universe and the all-path soft
score `J_shgdp`), the lexicographic Preserve/Connectivity selection rules,
and the BO objectives — it does not reuse the legacy one-stage SoftDP or
`C_min`/top-P verifier contract in `experiment/pipelines/core/`.

## Status

**Implemented and unit-tested (52/52 toy tests passing, `run_all_tests.py`),
without any GPU or WRS robot dependency:**

| Module | Covers |
|---|---|
| `mode_index.py` | Flat `(grasp, family)` mode layout; same-layer action costs (stay / IK switch / regrasp) |
| `softdp.py` | `nmin`, two-stage EBM-SoftDP (`c_bar`, `F_0`/`F_1`, interior release), `J_pos`, `J_btl`, independent one-stage `J_1dp` diagnostic |
| `hgdp.py` | Phase-expanded HG-DP, fixed template universe `|T_L| = U^L`, all-path `J_shgdp`, soft expected `N_rg`/`N_sw` (via autograd), Viterbi representative path |
| `selection.py` | Binary lexicographic Preserve/Connectivity/repair selection with typed empty-set failures |
| `bo_objectives.py` | Case-specific `L_c` BO losses (FP/FC/IP/IC) |
| `ebm_cost.py` | Calibrated `c = softplus((E - h_e) / t_e)` mode cost |
| `bspline.py` | Single-resample-per-step, piecewise-differentiable B-spline evaluation; `J_dev` (parameter-aligned across variable-length trajectories); `J_geo` |
| `proposal.py` | `J_pr` assembly; equal-gradient-budget Adam/Langevin search |
| `exp1_metrics.py` | Common-pool `H_K`/`S_K`/`G_K`/rank-correlation/AUROC aggregation |
| `exp2_metrics.py` | Four-case `R_K`/`I_K`/`ΔJ`/conditional-mean aggregation |
| `stats.py` | Task-level bootstrap CI |

Every toy test cross-checks the vectorized/production code path against an
independent brute-force or naive reference implementation (see each
`test_*.py`'s docstrings) — this caught two real bugs during development
(an autograd-detaching `float()` call in `mode_index.action_matrix`, and a
curve-family mismatch between `bspline_paths.generate_bspline_trajectory`'s
chord-length-parametrized scipy spline and the paper's uniform-knot
`B @ control_points` construction).

Run the full gate:

```bash
cd wrs/HuGroup_Qin/Drag_project
PYTHONPATH=. python3 -m experiment.protocol_v2.run_all_tests
```

**Also implemented AND executed end-to-end (calibration contract, outside
this package but part of the same plan section) — this required the WRS
conda env + GPU, and has now actually been run in this repo, not just
written:**

- `family_aware_ebm/data/split_npz.py` — pose-region grid split (fixes the
  paper's stated leakage requirement; the previous version used a plain
  random shuffle). **Re-ran** on a fresh export from the original D_path
  source (`data_collection/result/bottle_dpath_57_family_aware.pkl`, 100k
  poses): 542 grid cells (`cell_size_xy=0.05`), 84,080 train / 15,920 val
  samples, manifest at `family_aware_ebm/data/train_family_aware_split_manifest.json`
  (`split_assignment_hash=3ef0a9a0b06a4678fcdf36739d94e661`).
- **Retrained** the EBM under this split (`train.py`, 40 epochs,
  GTX 1080 Ti, `--no_wandb`): `val_auprc=0.9289`, `AUROC=0.997`,
  `MRR=0.984` — matches (slightly exceeds) the old leaky-split run's
  `val_auprc=0.919`.
- `family_aware_ebm/calibrate.py` — validation-F1 `h_e` + validation-NLL
  `t_e` calibration, AUROC/AUPRC/ECE/confusion-matrix report. **Ran** on
  the retrained checkpoint's (leak-free) validation split:
  `h_e=-1.800`, `t_e=0.368`, `F1=0.844`, `AUROC=0.997`, `AUPRC=0.929`,
  `ECE(10-bin)=0.0036` (well-calibrated) — report archived at
  `family_aware_ebm/calibration/report_v2.json`.
- `family_aware_ebm/utils/checkpoint.py` — `protocol_version`, `loss_cfg`,
  and `calibration` metadata persisted on every checkpoint;
  `get_calibration()`/`assert_protocol_version()` for downstream callers.
  **Verified**: `checkpoints/family_aware_ebm/best.pt` now self-describes
  `protocol_version="j_shgdp_v1"` + full calibration metadata, and an
  end-to-end smoke test (`model.forward_dense(...)` on this real checkpoint
  → `experiment.protocol_v2.ebm_cost.mode_cost`) produces finite,
  nonnegative costs on the GPU.
- A baseline calibration report was reproduced from the (now-deleted)
  legacy checkpoint before deletion, for cross-checking:
  `family_aware_ebm/calibration/baseline_legacy_ckpt_report.json`
  (`h_e≈-1.81`, `t_e≈0.36`, on the OLD random-split validation set). The
  two `h_e` values (`-1.81` old leaky split vs. `-1.80` new pose-region
  split) agree closely, suggesting the leakage in the old split was not
  large enough to meaningfully bias this particular threshold for this
  dataset -- but the new split is the one that satisfies the paper's
  stated no-leakage requirement and is what all future checkpoints should
  use.

## What still requires a live GPU + WRS robot environment

**Update**: this repo DOES have a working GPU (GTX 1080 Ti) and a `wrs`
conda env with the robot stack importable (`conda activate wrs`); the
original "no GPU/robot available" assessment was a sandbox default
restriction, not a real hardware/software gap. EBM retraining +
calibration (item 1, previously listed here) has since been executed for
real — see the "calibration contract" section above.

**Also now executed for real: item "wiring `hgdp.py` to real IK data".**
`experiment/protocol_v2/hgdp_from_qlists.py` bridges cached per-waypoint IK
Q-lists (`trajectory['grasps'][k]['Q']`, already computed by WRS and stored
in the trajectory-cache pkl, ``store_q=true``) into `hgdp.py`'s
`valid`/`drag_valid` contract, reusing the existing, already-tested
`family_indexed_Q`/`joint_linf_dist_periodic` helpers from
`experiment/hard_check/branch_dp.py` (this first version approximates
drag-edge validity by directly comparing two independently-enumerated
cached Q-list entries, rather than the paper's live seeded-IK-continuation
check -- see "Update 2" below for the exact version). Ran `hgdp_verify`
end-to-end on:

- all 40 trajectories in `bspline_near_infeasible_smoke_bottle_57.pkl`
  (`K=57` grasps, `n_pos` 44–300): **40/40 `hard_pass` agreement** with the
  legacy verifier's `full_dp.success`, mean **0.34 s**/trajectory.
- all 200 trajectories in `bspline_near_infeasible_full_bottle_57.pkl`:
  **199/200 agreement**, mean **0.45 s**/trajectory (total 90 s).
- The single disagreement (`simple_00052_a000199_s0.0100`) was diagnosed,
  not a bug: the legacy DP's optimal path performs a regrasp at layer 37
  to a grasp/family that is valid at the *target* pose but NOT valid at
  the *source* (release) pose one layer earlier -- something the legacy
  adjacent-layer DP does not check. The paper's HG-DP explicitly requires
  "the added `c_l(v)` requires the target grasp-family mode to be feasible
  at the same [release] pose" (Sec. "Two-Stage EBM-SoftDP"), which
  `protocol_v2` correctly enforces and the legacy DP does not -- i.e. this
  is the new, intentionally stricter protocol correctly rejecting a
  trajectory the old, looser one incorrectly accepted, not a
  discrepancy to fix.

**Update 2: item 1 (live seeded IK drag-edge continuation) is now DONE.**
The paper's actual Eq. drag_ok (`main.tex` no longer describes `R+1`
sub-sampling -- see the current appendix "HG-DP Recursion": "A drag edge
keeps the grasp and IK family fixed and checks seeded IK continuation
between two consecutive resolution-controlled waypoints. No additional
edge sub-samples are inserted.") is implemented in
`experiment/protocol_v2/hgdp_seeded_continuation.py`:
`robot.ik(tgt_pos, tgt_rotmat, seed_jnt_values=q_a, option="single")` seeds
IK at waypoint `l+1` from the valid state at `l`, then checks joint
continuity (`tau_j`), family preservation, arm collision, and agreement
with the independently enumerated endpoint state (`epsilon_q`) -- exactly
Eq. drag_ok. Wired into `hgdp_from_qlists.py` via `drag_edge_mode="seeded_live"`.

Ran on all 40 trajectories in `bspline_near_infeasible_smoke_bottle_57.pkl`
with the FULL 57-grasp set (not a subset): **40/40 `hard_pass` agreement**
with the legacy verifier, total wall time **98.7 s** (0.3 s–13.6 s per
trajectory depending on `n_pos` and valid-state density) -- i.e. the
paper-exact drag-edge check is both correct and fast enough to run at full
dataset scale directly, no caching/batching required for this grasp count.

**Update 3: the full pipeline (not just the verifier) has now been run
end-to-end on real WRS data via `experiment/protocol_v2/repair_v2.py`** --
a new, self-contained single-trajectory implementation of paper
Algorithm 1 (fit + resample-once -> verify tau^0 -> `S` Langevin proposals
-> live HG-DP on top-`K` -> lexicographic selection), built entirely from
the tested `protocol_v2` pieces plus two new bridges:

- `ebm_bridge.py` connects a calibrated `FamilyAwareRuntime` checkpoint to
  `proposal.compute_j_pr` by reusing the existing, already-tested
  `family_softdp.compute_family_aware_energy_matrix` (SE(2) -> SE(3) ->
  `rho(T)` -> `E_phi`) and `export_from_dpath._load_grasp_features` (grasp
  feature vector), so pose/grasp encoding is guaranteed consistent with how
  the checkpoint was trained -- not reimplemented from scratch.
- Two real test runs on cached trajectories + the live robot:
  - **Preserve, initially quasi-feasible** (`simple_00008_a000049_s0.0100`,
    `n_pos=57`): correctly identified `case="feasible_preserve"`; both
    Langevin proposals hard-passed but had slightly worse `J_shgdp`
    (139.1–139.2) than `tau^0` (133.4); the Preserve rule correctly kept
    `tau^0` itself rather than accepting a worse change. Total time 13.9 s.
  - **Connectivity, initially quasi-infeasible**
    (`simple_00034_a000182_s0.0100`, `n_pos=35`, legacy verifier also
    reports infeasible, `J_shgdp=inf`): all 3 top-`K` Langevin proposals
    achieved `hard_pass=True` with finite `J_shgdp` (208.3–212.9); the
    Connectivity rule correctly selected the lowest-`J_shgdp` candidate
    (`Dev=0.070`, well inside the `B_con=5.0` budget) -- i.e. the pipeline
    genuinely recovered quasi-feasibility for a trajectory the legacy
    verifier could not certify. Total time 45.8 s.

This demonstrates the new protocol's core claim (EBM-guided proposals +
live HG-DP screening can both preserve good trajectories and repair bad
ones) working end-to-end on real data, not just as isolated, tested
formulas. `repair_v2.py` is intentionally standalone -- it does not modify
or get called by the legacy `repair_common.py`/`bo_common.py` yet.

**Update 4: Exp.1's common-pool construction and scoring is also now
real-data-tested**, via the new `experiment/protocol_v2/exp1_v2.py`
(built directly on `repair_v2.py`'s validated pieces). It builds a
per-task pool of random perturbations + Langevin-optimized proposals,
deduplicates by rounded-waypoint hash, verifies each unique trajectory
ONCE via live seeded HG-DP, scores every proposal with every ranking
metric (`ebm_only`=J_pos, `ebm_softdp`=J_sdp, `sdp_plus_pose`,
`sdp_plus_pose_plus_btl`, `full_pr`=J_pr, plus `random`), and feeds the
result into `exp1_metrics.py`'s `H_K`/`S_K`/`G_K` aggregation. Smoke-tested
on 3 real small trajectories (7 unique proposals/task after dedup, 138 s
total): all wiring runs correctly end-to-end (pool construction, dedup,
live verification, scoring, metric aggregation), though 3 tiny
already-easy tasks are too few/small to draw any real ranking-quality
conclusion -- that requires the full held-out task set. Two documented
simplifications relative to the paper's exact protocol (see that module's
docstring): the pool uses one flagship Langevin optimizer plus random
perturbations rather than one optimizer per ranking score, and component
scales are z-normalized within the current pool rather than a separate
frozen calibration set. Both are isolated in one function for easy
replacement in a full run.

**Update 5: the four-case BO protocol is also now real-data-tested**, via
the new `experiment/protocol_v2/bo_v2.py` (built on `repair_v2.py` +
`bo_objectives.py`, using real Optuna). Each case uses a **case-specific
search space** (`CASE_SEARCH_SPACE`) and a **case-specific scalar loss**
(`bo_objectives.bo_objective`):

| Case | Loss (minimize) | Search bias |
|------|-----------------|-------------|
| FP | `mean(J̃ + 0.4 D̃)` | high `lambda_dev`, low `noise_std` |
| FC | `mean(J̃ + 0.1 D̃)` | low/mid `lambda_dev`, higher `noise_std` |
| IP | `(1-R_K) + eps_r mean(D̃ + 0.1 J̃)` on recovered | very high `lambda_dev` |
| IC | `(1-R_K) + eps_r mean(J̃ + 0.1 D̃)` on recovered | mid `lambda_dev`, more exploration |

`evaluate_trial_on_calibration_set` runs `repair_trajectory_v2` on every
calibration task with the trial's weights and converts each outcome to a
`bo_objectives.TaskOutcome`; `run_bo_study` wraps this in a real
`optuna.create_study(...).optimize(...)` loop. CLI study names use the
`_case_aware` suffix so older shared-space SQLite studies are not resumed.

**Update 6: `repair_common.py` now has a real, live production integration
point.** A new method, `"proposed_v2"`, is registered in
`method_registry.py` and dispatched inside
`repair_common._run_one_method`; `repair_common._run_v2_proposed_method`
calls `repair_v2.repair_trajectory_v2` and adapts its output into the
EXACT `mo` dict shape (`tau_run`, `ql_run`, `dp_out`, `t_ebm`, `t_wrs`,
`topk_records`, `extras`) every legacy method already returns, so
`run_method_and_build_row`'s row-building, `_finalize_row`'s CSV columns,
and `core_exp._compute_summary`'s aggregation all work **UNCHANGED** for
this method -- this is a real migration of one method into the production
dispatch path, not a parallel/disconnected script. `Exp2SoftDPContext`
gained two new fields (`h_e_calibrated`, `t_e_calibrated`), populated
automatically from the checkpoint's calibration metadata wherever
`family_aware_checkpoint` is already loaded.

Verified end-to-end by calling the actual `run_method_and_build_row`
entry point (not a bypass) on a real trajectory with a real robot: it
produced a complete, correctly-typed CSV row (`hard_success=True` matching
legacy, `case="feasible_preserve"`, all timing/deviation/roughness columns
populated) in 11.4 s.

**Important caveat this integration surfaced** (documented in the adapter's
docstring and in `extras`): `dp_ini_full` (the initial-trajectory
verification) is computed ONCE per trajectory, shared across every method
including `"initial"`/`"proposed"`/`"proposed_v2"`, and still uses the
LEGACY verifier for that shared computation. So a `proposed_v2` row's
`"J_sFDP_initial"` column is a **legacy** `J_sFDP` value, while its
`"J_sFDP_best_passed"` column is actually **`J_shgdp`** (different score,
different scale) -- computing `delta_J_sFDP_best@K` the way
`core_exp._compute_summary` currently does for legacy methods would
silently mix the two scales for `proposed_v2` rows. The adapter therefore
also emits a self-consistent `"j_shgdp_initial"` (both ends `J_shgdp`) in
`extras` for any `proposed_v2`-aware downstream analysis to use instead.
This is exactly the kind of subtle correctness issue that motivated doing
the migration method-by-method with live validation rather than a single
large rewrite.

**Update 7: `core_exp.py`'s `delta_J` caveat above is now fixed.**
`_build_result_rows` reads `r.get("j_shgdp_initial", r.get("J_sFDP_initial"))`
as the initial-score reference for `delta_J_sFDP_best`/`improved_flag`, so
`proposed_v2` rows (which populate `j_shgdp_initial` in `extras`) now
compare `J_shgdp` against `J_shgdp`, while every other method (whose rows
never set that key) is unaffected and still falls back to the legacy
`J_sFDP_initial`.

**Update 8: a real CLI entry point for the four-case BO studies now
exists**, `experiment/pipelines/cli/run_bo_v2.py`. It reuses
`bo_common.BORunner.__init__`'s WRS/robot/EBM/cache loading (so robot init
and cache parsing are not duplicated), loads `h_e`/`t_e` from the
checkpoint's calibration metadata, splits the cache's trajectories into a
calibration-task subset by the requested case's feasible/infeasible split,
and calls `bo_v2.run_bo_study` -- i.e. `bo_v2.py` is no longer
smoke-test-only, it is reachable from a real `python -m ...` command with
CLI args for `--case`/`--n_cal`/`--n_trials`/etc. This CLI is new and not
yet run at the paper's full `N_cal=20`/`N_trials` scale (that is item 2
below); it has been compiled but not executed against the live robot in
this session.

**Update 9: same treatment for Exp.1** -- `experiment/pipelines/cli/run_exp1_v2.py`
is the real driver `consistency.py` (legacy `J_SDP`/`J_pose`/`J_bal`
version) is being superseded by, not an edit to that file (same rationale
as `run_bo_v2.py` next to `bo_common.py`): it reuses `BORunner` for
loading, picks `--n_tasks` random trajectories from the cache, builds each
task's common pool via `exp1_v2.build_common_pool_for_task`, and aggregates
every method (`random`/`ebm_only`/`ebm_softdp`/`sdp_plus_pose`/
`sdp_plus_pose_plus_btl`/`full_pr`) with `exp1_metrics` (`H_K`/`S_K`/`G_K`
sweep, Spearman/Kendall with bootstrap CI, pooled hard-pass AUROC/AP).
**Ran end-to-end on 2 real trajectories** (`n_random=2`, `n_optimized=2`,
`opt_steps=5`, both initially hard-feasible, 10 pool entries total, 116 s):
produced a complete, sane summary JSON -- `ebm_softdp`/`full_pr` both got
`spearman_rho=1.0` against `J_shgdp` (as expected on small easy pools where
the SoftDP term dominates ranking), `random` got `rho=-0.25`, all six
methods' `H_K`/`S_K`/`G_K` computed correctly. Both `run_bo_v2.py` and
`run_exp1_v2.py` needed a `--device cpu` override added (`cfg.device` is
forced to CPU by default in both, with a docstring/help pointer to the
device-placement item below) to avoid the `cuda`/CPU tensor mismatch
between `fa_rt` (checkpoint default device) and `protocol_v2`'s
CPU-default `action_matrix`/spline tensors -- this is the same
device-placement caveat already tracked in item 1, now surfaced (and
worked around at the CLI level, not yet fixed at the root) by both new
CLIs rather than only `repair_v2.py`'s manual smoke tests.

**Update 10: the device-placement issue (root cause, not a workaround) is
now fixed.** The actual bug was in `ebm_bridge.make_local_cost_fn`:
`FamilyAwareRuntime.compute_energies_torch` ALWAYS moves its inputs to
`fa_rt.device` and returns its output there too, so the local mode-cost
tensor `c` came back on `fa_rt.device` (e.g. `cuda`) even when the caller
(`p_bar`, `action_matrix`, `ctrl0`, ...) was on CPU (`protocol_v2`'s
default); the old `return c.to(dtype=p_bar.dtype)` only fixed the dtype,
not the device, so anything downstream that combined `c` with a
CPU-default `protocol_v2` tensor crashed with a device-mismatch error the
moment `fa_rt` was NOT already on CPU. Fixed by also moving `c` back to
`p_bar.device` (`c.to(device=p_bar.device, dtype=p_bar.dtype)`; device
transfer is differentiable, so gradients are unaffected). **Verified**: the
full `run_exp1_v2.py` pipeline now runs correctly end-to-end with
`--device cuda` (`fa_rt` on the GPU, every other `protocol_v2` tensor
still on CPU) on 2 real trajectories, producing byte-identical timings to
the CPU-`fa_rt` run. `run_bo_v2.py`/`run_exp1_v2.py`'s `--device` flag is
no longer a forced CPU workaround -- it only selects where the EBM
forward/backward pass itself runs; both values are now safe.

**Update 11: `exp1_v2.py`'s two documented simplifications are now
paper-exact.** `build_common_pool_for_task` (via a new `build_candidates`
helper, refactored out for reuse) now:

- Runs one `langevin_search` per compared score (`_optimizer_variants`:
  `ebm_only`/`ebm_softdp`/`sdp_plus_pose`/`sdp_plus_pose_plus_btl`, each
  zeroing every other connectivity/deviation/geometry weight so that score
  is its own gradient objective, plus `full_pr` using the actual deployed
  `ProposalWeights`) instead of one flagship full-objective optimizer --
  matching main.tex Sec. "Exp.~1"'s "equal numbers of random B-spline
  perturbations and proposals produced by EVERY compared optimizer".
  Scoring itself (the `j_pos`/`j_sdp`/`j_btl`/`j_pr` VALUES reported for
  ranking) still uses one fixed convention (the deployed `weights`) for
  every candidate regardless of which optimizer generated it, per "every
  metric is evaluated on the SAME pool, avoiding a bias".
- Added `FrozenScale`/`fit_frozen_scale`: fits per-component
  (`j_pos`/`j_sdp`/`j_btl`) mean/std ONCE on a separate calibration task
  set (pooling every candidate's raw scores across that set), then
  `build_common_pool_for_task` uses `(x - frozen_mean)/frozen_std` for
  `sdp_plus_pose`/`sdp_plus_pose_plus_btl` on TEST tasks -- matching "a
  fixed validation-set scale, which is frozen for the test proposal
  pools". Passing `frozen_scale=None` keeps the in-pool z-score as an
  explicit, documented fallback for when no separate calibration set is
  worth the extra HG-DP calls (e.g. tiny smoke tests).

`run_exp1_v2.py` now selects `n_tasks + n_calibration_tasks` disjoint
trajectories, fits `FrozenScale` on the calibration subset first, then
scores the test subset with it (`--n_calibration_tasks 0` restores the
in-pool fallback). **Verified end-to-end on real robot data**: 2
calibration + 2 test tasks (one test task initially quasi-INfeasible, a
case the earlier smoke test hadn't covered), 16 unique pool entries after
dedup across both test tasks (13 hard-passed), frozen scale fit correctly
from the calibration set alone (`mean_j_sdp=172.6, std_j_sdp=54.2`, etc.),
and every method's `H_K`/`S_K`/`G_K`/Spearman/Kendall/AUROC computed
sensibly (`ebm_softdp` rho=1.0, `full_pr` rho=0.99, `sdp_plus_pose(+btl)`
rho=0.81-0.84, `random` rho=0.15 -- exactly the expected ordering), total
313.7 s for this small run.

The remaining items are genuinely large, still-pending engineering work,
not blocked by missing hardware or an open algorithmic question, or are
optional cleanup:

1. **(Optional) Retiring/rewriting the legacy `consistency.py` itself.**
   `run_exp1_v2.py` (Updates 9/11) is now a complete, paper-exact,
   real-data-validated standalone replacement for `consistency.py`'s role
   (same relationship as `run_bo_v2.py` to `bo_common.py`); nothing
   currently still depends on `consistency.py`'s legacy J_SDP/J_pose/J_bal
   scoring convention outside itself. It has not been deleted or edited in
   this session since the two use materially different, incompatible
   scoring conventions and deleting a working legacy file is a one-way
   door -- but it is no longer required reading for a full Exp.1 run,
   which should use `run_exp1_v2.py`.
2. **Running Exp.1 (`run_exp1_v2.py`), the four-case BO studies
   (`run_bo_v2.py`, now with the paper's `N_cal=20`/`N_test=100`, not this
   session's 2-4-task smoke scale), Exp.2, the fixed qualitative cases,
   and the appendix ablation/discretization/downstream-planning studies**
   at full scale — each involves O(100+) trajectories x multiple
   methods/trials x live HG-DP calls (this session's smoke runs: ~1-14 s/
   HG-DP call, ~11-50 s/single-trajectory repair, ~25 s/BO trial-task,
   ~100-200 s/Exp.1 task with the now-5x-larger per-task optimizer-variant
   pool; a full run's wall-clock budget should be estimated from these and
   likely parallelized/cached), so should be launched as long-running
   background jobs.

**Update 12: memory-safety investigation and fix (both CLIs), so a
full-scale run does not risk being OOM-killed mid-study.** Before running
anything at full scale, a stress test of `run_bo_v2.py` (`n_cal=3`,
`n_trials=12`) showed steady RSS growth of roughly **150-300 MB per BO
trial with no plateau** across 9 observed trials (~1.7 GB -> ~5 GB).
Root-caused via two controlled diagnostics:

- Repeating the EXACT SAME `repair_trajectory_v2` call (identical
  `ProposalWeights`, same task, so identical WRS IK/collision queries
  every time) 10-20 times in a tight loop: RSS jumps once on the FIRST
  call, then is **byte-identical** for every subsequent call. No growth
  at all when nothing about the query varies.
- The same loop but sampling a NEW random `ProposalWeights` each
  iteration (i.e. an actual BO trial, across 3 real tasks): RSS grows
  by ~650-750 MB PER iteration, with or without an explicit
  `ctypes.CDLL(None).malloc_trim(0)` call after each iteration (trim did
  not help).

This isolates the growth to something inside WRS's native
IK/collision-checking stack (Panda3D/ODE/bullet bindings; no Python-level
cache, `lru_cache`, or unbounded dict was found anywhere in the relevant
call paths in this codebase or `wrs/robot_sim`/`wrs/modeling`) that scales
with how DIVERSE the queried poses/joint-configs are, not with raw call
count -- almost certainly native (non-Python-heap) memory that isn't
freed back to the OS, which `malloc_trim` cannot reach since it only
affects glibc's own arenas. This is squarely inside third-party/legacy
WRS library code, out of scope to patch here.

**Fix**: both `run_bo_v2.py` and `run_exp1_v2.py` now use a
driver/worker-subprocess architecture instead of one long-lived process:

- `run_bo_v2.py`: the Optuna study is now persisted to a SQLite file
  (`{case}_study.db` in `--out_dir`) instead of an in-memory study; the
  driver process spawns a FRESH worker subprocess for every
  `--trials_per_worker` trials (default 5), each worker loading the study
  via `optuna.load_study(...)`, running its batch, and exiting -- the OS
  reclaims all of that worker's native memory growth when it exits, so
  total growth is bounded to O(`trials_per_worker`) regardless of
  `--n_trials`. A per-worker `--max_rss_mb` (default 6000) circuit
  breaker (`study.stop()` via an Optuna callback) stops a worker early if
  it ever grows faster than expected, and the driver simply spawns a new
  worker for the remaining trials -- no trial's result is ever lost since
  each is saved to SQLite as it completes. Re-running the same command
  after any failure resumes from the SQLite study automatically
  (`load_if_exists=True`).
- `run_exp1_v2.py`: same pattern for both the calibration pass (fitting
  `FrozenScale`) and the test-task pass, batched by `--tasks_per_worker`
  (default 3); each worker writes its batch's results (raw scores for
  calibration, pool dumps for test tasks) to a JSON file as each task
  finishes, and the driver merges these across batches (calibration
  results are combined via the new `exp1_v2.frozen_scale_from_raw` helper
  before fitting the single `FrozenScale` used for every test batch).
  `build_candidates` was renamed from `_build_candidates` (dropped the
  leading underscore) since it is now a public cross-module entry point
  used directly by the CLI worker.

**Verified end-to-end on real robot data**: intentionally forced multiple
subprocess restarts (`--trials_per_worker 2` for a 4-trial BO study;
`--tasks_per_worker 1` for a 2+2-task Exp.1 run) and confirmed (a) each
new worker's baseline RSS does NOT carry over the previous worker's
growth (e.g. Exp.1 calibration batch 1 hit 4483 MB, batch 2 -- a brand
new process -- started back down at 2851 MB), (b) results are correctly
merged across batches into the same summary JSON shape as the
single-process version, byte-for-byte equivalent metrics to the earlier
(pre-batching) smoke tests on the same data. This makes both CLIs safe to
run at the paper's full `N_cal=20`/`N_trials`/`N_test=100` scale: with
`trials_per_worker=5`/`tasks_per_worker=3` (defaults), worst-case RSS
growth per subprocess lifetime is roughly 1.5-3 GB above the ~2 GB
per-process baseline, comfortably inside this machine's 47 GB available
RAM headroom (measured at the start of this investigation: 62 GB total,
36 GB free, 47 GB available) with a wide safety margin, and the
`--max_rss_mb` circuit breaker provides a second line of defense even if
some full-scale task/weight combination grows faster than the smoke tests
suggest. The only cost is a modest restart overhead (~20-40 s of
WRS/EBM/cache reloading per subprocess, i.e. per `trials_per_worker`
trials or `tasks_per_worker` tasks) -- a low, bounded price for guaranteed
memory safety at full scale.
