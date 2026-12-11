# prior-v7 experiment root

Frozen protocol: `manifest.json` + `smoke_gate.json`.

## Layout

| path | role |
|---|---|
| `common_pool/` | BO-free dual-scale random pool (Exp1+Exp2 shared) |
| `exp1_utility/` | exact `Q_k` / `F_K` spectrum |
| `exp2_surrogate/` | surrogate trend + Top-K (`S_K/H_K/G_K`) |
| `bo_ic/` | recomputed ComponentScales + IC cal IDs |
| `ic_repair_compact_v3_prior/` | Exp3 IC campaign |

## Run order

1. `python -m experiment.pipelines.cli.freeze_prior_v7 ...`
2. `python -m experiment.pipelines.cli.run_prior_v7_common_pool ...`
3. `bash experiment/pipelines/cli/run_prior_v7_after_pool.sh`  (Exp1+2)
4. After Exp2 gate passes: `bash .../run_prior_v7_after_pool.sh --with-bo`
5. `python -m experiment.pipelines.cli.sync_prior_v7_paper`

Do **not** reuse old `j_shgdp_v6_*` knee/scales/results.
