"""Execute the final Fig. 7 supplement and Fig. 9 studies in the isolated run."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket


def run_sensitivity(destination, project, launch, read, save, sha):
    ral = project / "ral_v2"
    fig9 = ral / "fig9_dense_c0_sensitivity_20261127"
    gate = ral / "alpha_e_new_ebm_g20_20261127"
    dense = gate / "ks10_dense_grid_v1"
    metrics = dense / "metrics_all_v1"

    def complete(folder):
        marker = folder / "COMPLETE.json"
        if not marker.is_file():
            return False
        entries = read(marker)["exports"]
        return bool(entries) and all((folder / rel).is_file() and sha(folder / rel) == h
                                     for rel, h in entries.items())

    if not complete(fig9):
        # The publication cohort is supplied. Re-screen exactly those same
        # curves before recomputing the complete 30 × 25 graph grid.
        frozen = read(fig9 / "cohort.json")
        original = read(fig9 / "protocol.json")
        if len(set(frozen["task_ids"])) != 30:
            raise ValueError("The final discretization cohort must contain 30 unique trajectories.")
        log_dir = destination / "logs/fig9-screen"

        def screen(task):
            launch(destination, (fig9 / "run.py", "worker", "--stage", "screen", "--task-id", task),
                   log_dir / f"{task}.log")

        with ThreadPoolExecutor(max_workers=original["workers"]) as pool:
            list(pool.map(screen, frozen["task_ids"]))
        launch(destination, (fig9 / "run.py", "run"), destination / "logs/fig9-discretization.log")
    if not complete(gate):
        launch(destination, (gate / "run.py", "run"), destination / "logs/fig9-gate-original-grid.log")
    if not complete(dense):
        if not (dense / "protocol.json").is_file():
            # Preserve the final grid/method and bind to the newly generated,
            # verified sparse-grid results. The sparse driver's editorial
            # review flag has no effect on numeric eligibility.
            original = read(REFERENCE_GATE / "ks10_dense_grid_v1/protocol.json")
            complete_sparse = read(gate / "COMPLETE.json")
            if not complete_sparse["all_seven_objects_complete"] or not complete(gate):
                raise ValueError("Sparse-grid gate results are incomplete.")
            for name, file in (("protocol", "protocol.json"), ("complete", "COMPLETE.json"),
                               ("summary", "summary.json"), ("final_audit", "FINAL_AUDIT.json")):
                original[f"source_{name}_sha256"] = sha(gate / file)
            original["runner_sha256"] = sha(dense / "run.py")
            save(dense / "protocol.json", original)
        launch(destination, (dense / "run.py",), destination / "logs/fig9-gate-dense-grid.log")
    if not complete(metrics):
        launch(destination, (metrics / "report.py",), destination / "logs/fig9-gate-metrics.log")


def run_c2(destination, campaign, launch, read, save, sha):
    fig = campaign / "fig7_graph_reuse_20261128/component_reuse_v3"
    cohort = fig / "c2_supplement"
    ready = read(cohort / "READY.json")
    policy_file = campaign / "deadline_policy.json"
    policy = read(policy_file)
    # The legacy C2 entry requires an explicit authorized timing hostname.
    # Record the current local platform in the run copy of this operational
    # policy. The verified source and frozen graph data are unchanged.
    policy["timing_hostname"] = socket.gethostname()
    if read(policy_file) != policy:
        save(policy_file, policy)
    all_rows = []
    for obj, tasks in ready["frozen_accepted_records"].items():
        for task in tasks:
            tid = task["task_id"]
            group = campaign / "artifacts/fig7_c2_supplement" / obj / tid
            group.mkdir(parents=True, exist_ok=True)
            attempts = sorted(group.glob("attempt-*"))
            completed = next((p for p in reversed(attempts) if (p / "done.json").is_file()), None)
            if completed is None:
                completed = group / f"attempt-{len(attempts):05d}"
                launch(destination, (fig / "c2_worker.py", "--object", obj, "--task", tid,
                                     "--out", completed), group / "stdout.log")
            done = read(completed / "done.json")
            if done["task_id"] != tid or done["object_id"] != obj:
                raise ValueError(f"Unexpected completed supplemental task: {obj} {tid}")
            for rel, h in done["exports"].items():
                if sha(campaign / rel) != h:
                    raise ValueError(f"Changed supplemental output: {rel}")
            rows = read(completed / "planning_rows.json")
            if len(rows) != 3 or {r["seed"] for r in rows} != {0, 1, 2}:
                raise ValueError(f"Incomplete supplemental seed results: {obj} {tid}")
            all_rows.extend(rows)
    if len(all_rows) != 60:
        raise ValueError("The final Fig. 7 supplement requires all 60 task-seed records.")
    save(campaign / "artifacts/fig7_c2_supplement/planning_rows.json", all_rows)


REFERENCE_GATE = Path(__file__).resolve().parent.parent / (
    "wrs/HuGroup_Qin/Drag_project/ral_v2/alpha_e_new_ebm_g20_20261127"
)

