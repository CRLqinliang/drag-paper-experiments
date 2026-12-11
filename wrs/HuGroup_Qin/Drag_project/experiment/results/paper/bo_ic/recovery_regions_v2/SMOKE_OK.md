# Smoke (union_regions)

4/4 tasks recovered under `recovery_regions_v2` progressive `union_regions`
(`n_ctrl=8`, `cut_window=1`, `max_patches=3`, `K=5`, seed_rep=0):

| task | recovered | elapsed_s | notes |
|------|-----------|-----------|-------|
| simple_00063_a000302_s0.0100 | True | 115.1 | rebase fewer_broken_segments → hard_pass |
| simple_00002_a000023_s0.0100 | True | 152.5 | hard_pass round 1 |
| simple_00021_a000108_s0.0100 | True | 350.4 | 2× rebase then hard_pass |
| simple_00013_a000097_s0.0100 | True | 93.4 | hard_pass |

Artifact: `smoke/union_regions_r0.json`.
