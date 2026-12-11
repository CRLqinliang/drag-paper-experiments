"""CPU-only extension of the audited alpha sweep, using frozen EBM energies."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
from pathlib import Path
import csv
import importlib.util
import multiprocessing
import os
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
PROJECT = ROOT.parents[2]
spec = importlib.util.spec_from_file_location("audited_alpha_parent", PARENT / "run.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
read, save, savez, sha, digest, locked = parent.read, parent.save, parent.savez, parent.sha, parent.digest, parent.locked
ALPHAS = [4., 8., 12., 16., 20., 24., 28., 32.]
SHARED = [4., 8., 16., 32.]


def status(phase, **kw):
    save(ROOT / "status.json", dict(updated_at=time.time(), phase=phase, **kw))


@lru_cache(None)
def protocol():
    original = parent.protocol()
    if not (ROOT / "protocol.json").exists():
        complete = read(PARENT / "COMPLETE.json")
        assert complete["all_seven_objects_complete"] and not complete["visual_review_pending"]
        for name in ("summary.json", "FINAL_AUDIT.json", "protocol.json"):
            assert sha(PARENT / name) == complete["exports"][name]
        save(ROOT / "protocol.json", dict(
            version="ks10_dense_grid_v1", created_at=time.time(), alphas=ALPHAS,
            reused_alphas=SHARED, added_alphas=[12., 20., 24., 28.],
            K_s=10, n_tasks=261, candidates_per_task=31, n_scores=64728,
            new_alpha_scores=32364, objects=original["objects"], lambda_eval=.25,
            source_protocol_sha256=sha(PARENT / "protocol.json"),
            source_complete_sha256=sha(PARENT / "COMPLETE.json"),
            source_summary_sha256=sha(PARENT / "summary.json"),
            source_final_audit_sha256=sha(PARENT / "FINAL_AUDIT.json"),
            model_binding_sha256=original["model_binding_sha256"],
            runner_sha256=sha(Path(__file__)),
            inputs="All 261 audited fixed ranking pools, wall scene, FPS20 analytic regular branches, seven new FA EBMs. No task/candidate/label selection or modification.",
            computation="Reuse saved float32 new-EBM energy matrices. CPU float32 softplus and production float64 SoftDP. All four shared alphas independently recomputed for backend consistency, their original cached scores reused exactly in final outputs.",
            reference_tolerance=original["reference_reproduction"],
            metric="Stable ascending J_esdp, then original index. S10=any hard_pass among first10. All261 tasks retained. Equal-object means.",
            uncertainty="5000 paired task-bootstrap resamples within object, seed20261127. Stored but not drawn, as requested.",
            resources=dict(host="local", cpu_workers=4, gpu_used=False, ssh_used=False),
            scope="Fixed-pool retrieval sensitivity, not new CMA optimization or full-plan success.",
        ))
    p = read(ROOT / "protocol.json")
    assert p["runner_sha256"] == sha(Path(__file__))
    assert p["source_protocol_sha256"] == sha(PARENT / "protocol.json")
    assert p["source_complete_sha256"] == sha(PARENT / "COMPLETE.json")
    assert p["model_binding_sha256"] == original["model_binding_sha256"]
    return p


def fingerprint(task):
    return digest([sha(ROOT / "protocol.json"), task])


def done_valid(task):
    out = ROOT / "scores" / task["job_id"]
    if not (out / "done.json").exists():
        return False
    d = read(out / "done.json")
    assert d["fingerprint"] == fingerprint(task)
    for rel, h in d["exports"].items():
        assert sha(out / rel) == h
    return True


def cpu_init():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)


def score(task):
    import torch
    from new_experiment.core.softdp import two_stage_softdp_fast
    from new_experiment.core.mode_index import ModeIndex
    p = protocol()
    out = ROOT / "scores" / task["job_id"]
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / "worker.lock", blocking=False):
        if done_valid(task):
            return task["job_id"]
        started = time.time()
        for stage in ("geometry", "energy", "scores"):
            assert parent.marker_valid(PARENT / stage / task["job_id"], stage, task)
        assert sha(PARENT / task["hard_labels"]) == task["hard_labels_sha256"]
        hard = read(PARENT / task["hard_labels"])
        assert len(hard) == 31
        assert [r["candidate_hash"] for r in hard] == task["task"]["candidate_hashes"]
        valid = np.array([bool(r["hard_pass"]) for r in hard])
        energy_dir = PARENT / "energy" / task["job_id"]
        audit = read(energy_dir / "model_audit.json")
        model = parent.protocol()["model_binding"]["objects"][task["object_id"]]["fa"]
        assert audit["checkpoint_sha256"] == model["sha256"]
        assert audit["h_e"] == model["h_e"] and audit["t_e"] == model["t_e"]
        assert audit["model_binding_sha256"] == p["model_binding_sha256"]
        alpha = torch.tensor(ALPHAS, dtype=torch.float32)[:, None, None]
        computed, independent_error = [], 0.
        with np.load(energy_dir / "energies.npz") as energy:
            for i in range(31):
                e = torch.as_tensor(energy[f"E_{i}"], dtype=torch.float32)
                c = torch.nn.functional.softplus(alpha * (e[None] - model["h_e"]) / model["t_e"])
                c = c.to(torch.float64) / c.shape[-2]
                values, _ = two_stage_softdp_fast(c, ModeIndex(20, 8), .125, .125, 1.)
                values = values.numpy()
                assert np.isfinite(values).all()
                if i == 0:
                    oracle = parent.independent_score(c.numpy(), .25)
                    independent_error = float(np.max(abs(values - oracle)))
                    assert np.allclose(values, oracle, atol=1e-10, rtol=1e-11)
                computed.append(values)
        matrix = np.asarray(computed).T
        reference_error = 0.
        tolerance = {k: p["reference_tolerance"][k] for k in ("atol", "rtol")}
        with np.load(PARENT / "scores" / task["job_id"] / "scores.npz") as old:
            old_alphas = old["alphas"].tolist()
            for a in SHARED:
                ai, oi = ALPHAS.index(a), old_alphas.index(a)
                old_values = old["scores"][oi]
                reference_error = max(reference_error, float(np.max(abs(matrix[ai] - old_values))))
                assert np.allclose(matrix[ai], old_values, **tolerance), (task["job_id"], a, reference_error)
                check_order = np.argsort(matrix[ai], kind="stable")[:10]
                original_order = np.argsort(old_values, kind="stable")[:10]
                assert bool(valid[check_order].any()) == bool(valid[original_order].any())
                matrix[ai] = old_values
        rows = []
        for a, values in zip(ALPHAS, matrix):
            top = np.argsort(values, kind="stable")[:10]
            rows.append(dict(alpha_e=a, s10=int(valid[top].any()), top10_indices=top.tolist()))
        savez(out / "scores.npz", alphas=np.array(ALPHAS), scores=matrix)
        save(out / "metrics.json", dict(job_id=task["job_id"], object_id=task["object_id"],
             task_id=task["task"]["task_id"], n_valid=int(valid.sum()), by_alpha=rows))
        save(out / "verification.json", dict(source_energy_done_sha256=sha(energy_dir / "done.json"),
             source_score_done_sha256=sha(PARENT / "scores" / task["job_id"] / "done.json"),
             checkpoint_sha256=model["sha256"], model_binding_sha256=p["model_binding_sha256"],
             cpu_reference_max_error=reference_error, reference_alpha_checks=4 * 31,
             independent_dp_max_error=independent_error, independent_alpha_checks=8))
        save(out / "done.json", dict(fingerprint=fingerprint(task), elapsed_s=time.time() - started,
             exports={n: sha(out / n) for n in ("scores.npz", "metrics.json", "verification.json")}))
    return task["job_id"]


def report():
    p = protocol()
    tasks = parent.protocol()["tasks"]
    rows, exports, max_error, independent_error = [], {}, 0., 0.
    for task in tasks:
        assert done_valid(task)
        out = ROOT / "scores" / task["job_id"]
        rows.append(read(out / "metrics.json"))
        v = read(out / "verification.json")
        max_error = max(max_error, v["cpu_reference_max_error"])
        independent_error = max(independent_error, v["independent_dp_max_error"])
        for name, h in read(out / "done.json")["exports"].items():
            exports[str((out / name).relative_to(ROOT))] = h
    summary = dict(alphas=ALPHAS, n_tasks=261, n_candidates=8091, K_s=10,
                   n_available_pools=sum(r["n_valid"] > 0 for r in rows), objects={}, macro={})
    assert summary["n_available_pools"] == 217
    bootstrap = []
    rng = np.random.default_rng(20261127)
    for oid in p["objects"]:
        selected = [r for r in rows if r["object_id"] == oid]
        m = np.array([[v["s10"] for v in r["by_alpha"]] for r in selected])
        n = len(selected)
        means = m.mean(axis=0)
        bootstrap.append(m[rng.integers(0, n, size=(5000, n))].mean(axis=1))
        summary["objects"][oid] = dict(n_tasks=n, by_alpha=[dict(alpha_e=a, s10=float(x),
            hits=int(m[:, i].sum())) for i, (a, x) in enumerate(zip(ALPHAS, means))])
    boot = np.asarray(bootstrap).mean(axis=0)
    old = read(PARENT / "FINAL_AUDIT.json")
    for i, a in enumerate(ALPHAS):
        hits = sum(r["by_alpha"][i]["s10"] for r in rows)
        if a in SHARED:
            assert hits == old["counts"][str(a)]["top10_valid_hits"]
        summary["macro"][str(a)] = dict(alpha_e=a, hits=hits,
            s10=float(np.mean([summary["objects"][o]["by_alpha"][i]["s10"] for o in p["objects"]])),
            ci95=np.quantile(boot[:, i], [.025, .975]).tolist())
    save(ROOT / "per_task.json", rows)
    save(ROOT / "summary.json", summary)
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=["object", "alpha_e", "n_tasks", "hits", "s10"])
        w.writeheader()
        for oid, result in summary["objects"].items():
            for item in result["by_alpha"]:
                w.writerow(dict(object=oid, n_tasks=result["n_tasks"], **item))
        for item in summary["macro"].values():
            w.writerow(dict(object="seven_object_mean", n_tasks=261,
                            **{k: item[k] for k in ("alpha_e", "hits", "s10")}))
    save(ROOT / "VERIFIED.json", dict(verified_at=time.time(), n_jobs=261,
         n_export_hashes=len(exports), n_scores=64728, new_alpha_scores=32364,
         independent_dp_checks=2088, cpu_reference_checks=32364,
         shared_alpha_hits_reproduced=True, shared_scores_reused_exactly=True,
         cpu_reference_max_error=max_error, independent_dp_max_error=independent_error,
         new_model_binding_sha256=p["model_binding_sha256"], protocol_sha256=sha(ROOT / "protocol.json"),
         summary_sha256=sha(ROOT / "summary.json")))
    for name in ("protocol.json", "summary.json", "summary.csv", "per_task.json", "VERIFIED.json"):
        exports[name] = sha(ROOT / name)
    save(ROOT / "COMPLETE.json", dict(completed_at=time.time(), n_jobs=261,
         n_scores=64728, all_seven_objects_complete=True, exports=exports))
    status("complete", completed=261, total=261)
    print("COMPLETE", summary["macro"], flush=True)


def main():
    with locked(ROOT / "coordinator.lock", blocking=False):
        p = protocol()
        tasks = parent.protocol()["tasks"]
        assert len(tasks) == 261
        todo = [t for t in tasks if not done_valid(t)]
        completed = len(tasks) - len(todo)
        status("scoring", completed=completed, total=261)
        iterator = iter(todo)
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=cpu_init) as pool:
            pending = set()
            for _ in range(min(4, len(todo))):
                pending.add(pool.submit(score, next(iterator)))
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    job = future.result()
                    completed += 1
                    print("SCORED", completed, "/261", job, flush=True)
                    status("scoring", completed=completed, total=261)
                    task = next(iterator, None)
                    if task is not None:
                        pending.add(pool.submit(score, task))
        report()


if __name__ == "__main__":
    main()
