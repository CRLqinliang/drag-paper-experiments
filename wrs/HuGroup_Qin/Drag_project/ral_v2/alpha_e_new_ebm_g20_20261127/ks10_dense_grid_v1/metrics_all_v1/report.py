"""Extend the frozen dense-grid score cache with the original rho/AP metrics.

No score, label, checkpoint, sampling rule, or existing completion marker is changed.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import time

import numpy as np

OUT = Path(__file__).resolve().parent
DENSE = OUT.parent
PARENT = DENSE.parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    protocol = read(PARENT / "protocol.json")
    dense_summary = read(DENSE / "summary.json")
    complete = read(DENSE / "COMPLETE.json")
    original = {row["job_id"]: row for row in read(PARENT / "per_task.json")}
    dense_rows = {row["job_id"]: row for row in read(DENSE / "per_task.json")}
    original_summary = read(PARENT / "summary.json")
    alphas = dense_summary["alphas"]
    assert alphas == list(range(4, 33, 4))
    # Execute only the original pure metric definition, not its runner or imports.
    source = (PARENT / "run.py").read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "metrics")
    definition = ast.get_source_segment(source, node)
    scope = {"np": np, "math": math}
    exec(compile(definition, str(PARENT / "run.py"), "exec"), scope)
    metrics = scope["metrics"]
    inputs, rows, shared_checks = {}, [], 0
    for path in [PARENT / "protocol.json", PARENT / "run.py", PARENT / "per_task.json",
                 PARENT / "summary.json", DENSE / "COMPLETE.json", DENSE / "FINAL_AUDIT.json",
                 DENSE / "summary.json", DENSE / "per_task.json"]:
        inputs[str(path)] = sha(path)
    for task in protocol["tasks"]:
        job = task["job_id"]
        label_path = PARENT / task["hard_labels"]
        assert sha(label_path) == task["hard_labels_sha256"]
        hard = read(label_path)
        assert [h["candidate_hash"] for h in hard] == task["task"]["candidate_hashes"]
        score_path = DENSE / "scores" / job / "scores.npz"
        assert sha(score_path) == complete["exports"][str(score_path.relative_to(DENSE))]
        inputs[str(label_path)] = sha(label_path)
        inputs[str(score_path)] = sha(score_path)
        scores = np.load(score_path, allow_pickle=False)
        assert scores["alphas"].tolist() == alphas
        assert scores["scores"].shape == (8, 31)
        values = []
        for index, alpha in enumerate(alphas):
            value = metrics(hard, scores["scores"][index])
            dense_value = dense_rows[job]["by_alpha"][index]
            assert value["s10"] == dense_value["s10"]
            assert value["top10_indices"] == dense_value["top10_indices"]
            old = next((v for v in original[job]["by_alpha"] if v["alpha_e"] == alpha), None)
            if old is not None:
                for key in ("rho_j", "ap", "s10"):
                    assert value[key] == old[key] or (math.isnan(value[key]) and math.isnan(old[key]))
                    shared_checks += 1
            values.append(dict(alpha_e=alpha, **value))
        rows.append(dict(job_id=job, object_id=task["object_id"],
                         task_id=task["task"]["task_id"], by_alpha=values))
    assert len(rows) == 261 and shared_checks == 261 * 4 * 3
    objects, macro = {}, {}
    for oid in protocol["objects"]:
        subset = [r for r in rows if r["object_id"] == oid]
        objects[oid] = dict(n_tasks=len(subset), by_alpha=[])
        for i, alpha in enumerate(alphas):
            value = dict(alpha_e=alpha)
            for metric in ("rho_j", "ap", "s10"):
                v = np.asarray([r["by_alpha"][i][metric] for r in subset])
                value[metric] = float(np.nanmean(v))
                value["n_" + metric] = int(np.isfinite(v).sum())
            objects[oid]["by_alpha"].append(value)
    for i, alpha in enumerate(alphas):
        value = dict(alpha_e=alpha)
        for metric in ("rho_j", "ap", "s10"):
            value[metric] = float(np.mean([o["by_alpha"][i][metric] for o in objects.values()]))
            value["n_" + metric] = sum(o["by_alpha"][i]["n_" + metric] for o in objects.values())
        assert value["n_rho_j"] == value["n_ap"] == 217 and value["n_s10"] == 261
        assert value["s10"] == dense_summary["macro"][str(alpha)]["s10"]
        value["hits"] = dense_summary["macro"][str(alpha)]["hits"]
        if str(alpha) in original_summary["macro"]:
            for metric in ("rho_j", "ap", "s10"):
                assert value[metric] == original_summary["macro"][str(alpha)][metric]
        macro[str(alpha)] = value
    save("per_task.json", clean(rows))
    save("summary.json", dict(alphas=alphas, n_tasks=261, n_candidates=8091,
         K_s=10, aggregation="Equal-object means of within-object task means.",
         undefined="44 pools have no graph-valid candidate: rho/AP undefined, S10=0.",
         metric_definitions=dict(rho_j="Within-pool Spearman against J_hgdp; infinities tied at 1e6.",
             ap="Average precision for hard-valid retrieval under stable ascending soft-score order.",
             s10="Any graph-valid candidate in the ten lowest soft scores, on all 261 pools."),
         objects=objects, macro=macro))
    with (OUT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(macro.values()))))
        writer.writeheader()
        writer.writerows(macro.values())
    save("VERIFIED.json", dict(source_inputs_sha256=inputs,
         metric_definition_sha256=hashlib.sha256(definition.encode()).hexdigest(),
         script_sha256=sha(Path(__file__)), shared_per_pool_metric_checks=shared_checks,
         dense_top10_checks=261 * 8, unchanged_score_values=64728,
         shared_macro_metrics_exact=True, n_defined_rho_ap=217, n_all_s10=261))
    save("COMPLETE.json", dict(completed_at=time.time(), n_tasks=261, n_scores=64728,
         exports={name: sha(OUT / name) for name in
             ["report.py", "per_task.json", "summary.json", "summary.csv", "VERIFIED.json"]}))
    for value in macro.values():
        print(value)


if __name__ == "__main__":
    main()
