# Connectivity-Driven Drag Trajectory Optimization

Single-workstation reproduction package for **Connectivity-Driven Drag Trajectory Optimization via Energy-Based Soft Dynamic Programming** by Liang Qin, Weiwei Wan, Yidi Li, and Kensuke Harada.

The default run computes the full paper campaign using the published checkpoints and frozen task identities. It measures timing on the workstation executing the run. The data, weights, source snapshots and published reference results are included in the bundle and checked before execution.

## Run the complete paper experiment

Use Linux, Python 3.11 or newer, a CUDA-capable GPU and a CUDA-enabled PyTorch installation. Install the remaining experiment dependencies:

```sh
python -m pip install -r requirements-paper.txt
python reproduce.py verify
python reproduce.py plan
python reproduce.py run --output runs/paper
```

`run` executes the full campaign by default and stores the output in an isolated copy of the code and inputs. Repeat the same command with the same output directory to resume. Completed tasks are reused after their output hashes and dependency fingerprints have been checked. Timed jobs run without concurrent experiment jobs and use the paper's within-job workers. The Linux CUDA stack and platform identity are recorded in `runs/paper/.reproduction.json`.

Results are written to `runs/paper/paper-results/`. This includes Table I, per-object CSV/JSON data, verification and deformation curves, trajectory examples, shortlist and planning results, and the final discretization and gate plots. The original figure layout and published results are kept as references in the source bundle. Fresh timing values reflect the workstation's hardware.

`--study ranking`, `--study optimization`, `--study timing`, `--study downstream` and `--study sensitivity` run just that portion and its prerequisites. A subsequent full run in the same directory resumes the remaining stages.

## Re-run labeling or EBM training

```sh
python reproduce.py collect --output runs/collection
python reproduce.py train --output runs/retrained-ebm
```

The collection command re-labels the paper's frozen top-up poses with the original WRS collision/IK collector and reassembles the original split assignment. The training command starts from the exact final paper datasets and uses the original training, validation selection, calibration and test routines. Each uses its own output directory. Full paper evaluation uses the supplied paper checkpoints, whose identities are recorded in the campaign model binding. Retrained models are written to the training run and can be compared separately.

## Frozen identities

| Contents | Identity and coverage |
|---|---|
| Evaluation models | Seven objects, two variants per object, 14 matching checkpoints with embedded normalization and calibration |
| Paper model data | Seven objects and 28 final NPZ splits. Each object's 100,000 train, 10,000 validation, 10,000 calibration and 20,000 test poses are shared by the two model variants |
| Collection inputs | Fixed G20 grasp features, frozen top-up poses, 474 original label shards and original job definitions |
| Refinement and repair | 840 frozen task geometries, paired cohorts, sampled seeds and the original exact-search and surrogate methods |
| Ranking | 261 frozen pools, 31 candidates per pool, with per-candidate identity and HGDP labels |
| Downstream and sensitivity | Frozen planning, graph-handoff and sensitivity cohorts, including the supplemental C2 planning inputs |

The paper source trees are recorded in `PROVENANCE.json`. `SHA256SUMS` covers both the research code and archived data. The main manifest and original model binding are under `wrs/HuGroup_Qin/Drag_project/ral_v2/analytic_g20_100k80_20261126/`. Published numeric references are in `wrs/HuGroup_Qin/Drag_project/paper/updates/`. The WRS license is in `LICENSE`.

When distributing the repository separately from its data, keep the asset archive attached to the same release tag and restore files to their original relative paths before calling `verify`.

