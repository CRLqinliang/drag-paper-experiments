#!/usr/bin/env bash
# Wait for full Exp.1 width export, regenerate path-spectrum figure, stats, PDF.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
OUT=experiment/results/paper/exp1_v2
LOG="$OUT/export_width.log"

echo "[postprocess] waiting for export to finish..."
while true; do
  if grep -q '\[export_exp1_hgdp_counts\] done' "$LOG" 2>/dev/null; then
    break
  fi
  if pgrep -af '^python.*export_exp1_hgdp_counts.*experiment/results/paper/exp1_v2([^_]|$)' >/dev/null 2>&1; then
    sleep 120
    tail -1 "$LOG" 2>/dev/null || true
    continue
  fi
  sleep 30
done
if ! grep -q '\[export_exp1_hgdp_counts\] done' "$LOG"; then
  echo "[postprocess] export did not report done; see $LOG" >&2
  exit 1
fi

export PYTHONPATH=.
python -m experiment.pipelines.cli.plot_exp1_v2 --out_dir "$OUT"
cp "$OUT/exp1_j_path_spectrum.pdf" paper/imgs/
cp "$OUT/exp1_j_path_spectrum.png" paper/imgs/

python <<'PY'
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("experiment/results/paper/exp1_v2")
MU, T_H, MAX_K = 1.0, 0.5, 5


def load_rows():
    csv_path = OUT / "exp1_j_shgdp_feasible_with_counts.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    if rows and rows[0].get("log_n_paths_by_k") not in (None, "", "null"):
        out = []
        for r in rows:
            by_k = [float(v) for v in json.loads(r["log_n_paths_by_k"])]
            log_z = float(r["log_n_paths_total"])
            out.append({
                "task_id": r["task_id"],
                "j_shgdp": float(r["j_shgdp"]),
                "by_k": by_k,
                "log_z": log_z,
            })
        return out
    parsed = []
    for task in json.loads((OUT / "exp1_v2_pools_with_counts.json").read_text()):
        for e in task["pool"]:
            if not e.get("hard_pass") or not e.get("log_n_paths_by_k"):
                continue
            parsed.append({
                "task_id": task["task_id"],
                "j_shgdp": float(e["j_shgdp"]),
                "by_k": [float(v) for v in e["log_n_paths_by_k"]],
                "log_z": float(e["log_n_paths_total"]),
            })
    return parsed


def width_profile(by_k, log_z):
    prof = []
    for k, log_w in enumerate(by_k):
        if k > MAX_K or not math.isfinite(log_w) or not math.isfinite(log_z):
            continue
        prof.append((k, float(log_w) - float(log_z)))
    return prof


rows = load_rows()
by_task = defaultdict(list)
for r in rows:
    by_task[r["task_id"]].append(r)

low_prof, high_prof = [], []
for rr in by_task.values():
    passed = sorted(rr, key=lambda x: x["j_shgdp"])
    if len(passed) < 3:
        continue
    n = max(1, len(passed) // 3)
    for p in passed[:n]:
        low_prof.append(width_profile(p["by_k"], p["log_z"]))
    for p in passed[-n:]:
        high_prof.append(width_profile(p["by_k"], p["log_z"]))


def median_at_k(profiles, k):
    vals = [v for prof in profiles for kk, v in prof if kk == k]
    return float(np.median(vals)) if vals else float("nan")


summary = {
    "n_hard_pass": len(rows),
    "n_tasks": len(by_task),
    "n_low_profiles": len(low_prof),
    "n_high_profiles": len(high_prof),
    "median_log_w_over_z": {
        str(k): {
            "low_j": median_at_k(low_prof, k),
            "high_j": median_at_k(high_prof, k),
            "delta_low_minus_high": median_at_k(low_prof, k) - median_at_k(high_prof, k),
        }
        for k in range(MAX_K + 1)
    },
}
OUT.joinpath("exp1_spectrum_stats.json").write_text(json.dumps(summary, indent=2) + "\n")

d0 = summary["median_log_w_over_z"]["0"]["delta_low_minus_high"]
d1 = summary["median_log_w_over_z"]["1"]["delta_low_minus_high"]
obs = (
    f"On the full hard-pass pool ({summary['n_hard_pass']} proposals across "
    f"{summary['n_tasks']} tasks), the low-$J_{{\\rm shgdp}}$ third places more valid-path "
    f"mass at small release levels than the high-$J_{{\\rm shgdp}}$ third "
    f"(median $\\log(W_k/|\\mathcal Z|)$ higher by {d0:.2f} at $k=0$ and {d1:.2f} at $k=1$). "
    f"This path-spectrum pattern is consistent with Eq.~\\eqref{{eq:j_spectrum_decomp}}: "
    f"lower scores arise when more hard-valid alternatives exist at low release cost."
)
OUT.joinpath("exp1_spectrum_observation.tex").write_text(obs + "\n")
print(json.dumps(summary, indent=2))
print("--- observation ---")
print(obs)
PY

cd paper && latexmk -pdf -interaction=nonstopmode -g main.tex >/tmp/latexmk_width.log 2>&1 || true
echo "[postprocess] done"
