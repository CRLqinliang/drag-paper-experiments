"""Summarize Nova2 manual logs for paired_flat_v1."""
from __future__ import annotations

import csv
import json

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import CAMPAIGN, nova2_dir, summary_path, with_prior

OBJECTS = ("bottle", "bunny", "pitcher")


def _flag(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "ok", "yes")


def _rate(rows: list[dict], field: str) -> float | None:
    vals = [float(_flag(r[field])) for r in rows if str(r.get(field, "")).strip()]
    return sum(vals) / len(vals) if vals else None


def main(campaign: str = CAMPAIGN):
    root = nova2_dir(campaign)
    out = with_prior({"objects": {}})
    for oid in OBJECTS:
        tasks_p = root / f"{oid}_tasks.json"
        csv_p = root / f"{oid}_log.csv"
        tasks = json.loads(tasks_p.read_text()).get("tasks") if tasks_p.is_file() else {}
        rows = []
        if csv_p.is_file():
            with csv_p.open() as f:
                rows = [r for r in csv.DictReader(f) if r.get("task_id")]
        refinement = [r for r in rows if r.get("kind") == "refinement"]
        repair = [r for r in rows if r.get("kind") == "repair"]
        refinement_done = [
            r for r in refinement
            if str(r.get("init_exec_ok", "")).strip()
            and str(r.get("opt_exec_ok", "")).strip()
        ]
        repair_done = [
            r for r in repair
            if str(r.get("opt_graph_ok", "")).strip()
            and str(r.get("opt_plan_ok", "")).strip()
            and str(r.get("opt_exec_ok", "")).strip()
        ]
        expected_refinement = len((tasks or {}).get("refinement") or [])
        expected_repair = len((tasks or {}).get("repair") or [])
        out["objects"][oid] = {
            "n_refinement": expected_refinement,
            "n_repair": expected_repair,
            "n_refinement_logged": len(refinement_done),
            "n_repair_logged": len(repair_done),
            "complete": (
                len(refinement_done) >= expected_refinement
                and len(repair_done) >= expected_repair
                and expected_refinement > 0
                and expected_repair > 0
            ),
            "refinement": {
                "Init": _rate(refinement_done, "init_exec_ok"),
                "Opt": _rate(refinement_done, "opt_exec_ok"),
            },
            "repair": {
                "Graph": _rate(repair_done, "opt_graph_ok"),
                "Plan": _rate(repair_done, "opt_plan_ok"),
                "Exec": _rate(repair_done, "opt_exec_ok"),
            },
        }
    dest = summary_path("nova2", campaign)
    write_json_atomic(dest, out)
    print(json.dumps(out, indent=2))
    return dest


if __name__ == "__main__":
    main()
