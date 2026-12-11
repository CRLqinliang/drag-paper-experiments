"""Install the paper's scientific adapters on a local worker."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_ranking(root, job):
    from new_experiment.ral_v2 import e02_candidates
    from new_experiment.ral_v2.analytic_rerun.common import read
    from ranking_replay import replay

    obj = job["args"]["object_id"]
    task = job["args"]["task"]
    metadata = read(root / "historical_ranking_metadata.json")
    raw = metadata["objects"][obj]["tasks"][task["task_id"]]
    replay_seed = metadata.get("recovered_seeds", {}).get(obj, {}).get(task["task_id"], task["seed"])

    def generate(initial_se2, cfg, *, object_radius, seed: int, strict=True):
        if seed != task["seed"]:
            raise ValueError("Ranking seed differs from the frozen task.")
        return replay(initial_se2, cfg, object_radius=object_radius, seed=replay_seed,
                      recorded=raw, expected=task["candidate_hashes"])

    e02_candidates.generate_compact_candidates = generate


def install_timing(root, job):
    from new_experiment.ral_v2.analytic_rerun import protocol, studies, timing
    from new_experiment.ral_v2.analytic_rerun.common import read, save
    from native_memory_policy import install_timing_initializer
    from timing_sampling import effective_selection, execution_samples, is_curve_sample

    install_timing_initializer()
    amendment = read(root / "timing_sampling_amendment.json")
    original_samples = protocol.timing_samples
    original_timing = studies.timing
    original_replay = timing.replay_shortlists
    obj, kind = job["args"]["object_id"], job["args"]["kind"]
    picked = effective_selection(root, read(root / "manifest.json"), obj, kind, amendment)

    def samples(r, m, o, k):
        return execution_samples(r, m, o, k, amendment, original_samples)

    def replay(pool, blob, arrays, pos0, rot0, rcfg, row, **kwargs):
        if not is_curve_sample(row, picked):
            kwargs["ks"] = (3,)
        return original_replay(pool, blob, arrays, pos0, rot0, rcfg, row, **kwargs)

    def clock(r, m, args, out):
        exports = original_timing(r, m, args, out)
        data = read(out / "timing_rows.json")
        curve = [row for row in data if is_curve_sample(row, picked)]
        expected = {(row["task_id"], row["seed"], row["method"]) for row in picked}
        actual = {(row["task_id"], row["seed"], row["method"]) for row in curve}
        if actual != expected or len(curve) != len(expected):
            raise ValueError("Incomplete paired timing cohort.")
        save(out / "timing_curve_rows.json", curve)
        return exports

    protocol.timing_samples = samples
    timing.replay_shortlists = replay
    studies.timing = clock


def graph_handoff(root, _manifest, args, out):
    """Pass graphs from freshly measured Top-3 verification into the planner."""
    from new_experiment.ral_v2.analytic_rerun.common import read, rows, save, sha

    subject = args["object_id"]
    study = root / "fig7_graph_reuse_20261128"
    definition = load_file("paper_graph_handoff", study / "experiment.py")
    engine = definition.setup()
    protocol = read(study / "protocol.json")
    times = root / "artifacts" / f"timing_{subject}_refinement" / "results"
    tasks = read(root / "data" / subject / "paired_cohorts.json")["refinement_test"]
    cases = [(task, seed) for task in tasks for seed in (0, 1, 2)][args["start"]:args["end"]]
    wanted = set(cases)
    trials = {(row["task_id"], row["seed"]): row for row in rows(times / "trials.jsonl")
              if row["method"] == "cma_j_esdp"}
    cache = out / "rows.jsonl"
    prior = rows(cache) if cache.is_file() else []
    by_id = {(row["task_id"], row["seed"]): row for row in prior}
    if len(by_id) != len(prior) or not by_id.keys() <= wanted:
        raise ValueError("Partial graph-handoff results contain unexpected cases.")
    cfg = engine._rcfg(subject)
    pending = []
    for task, seed in cases:
        if (task, seed) in by_id:
            continue
        trial = trials[(task, seed)]
        candidate_json, candidate_npz = (times / trial[key] for key in ("candidate_json", "candidate_npz"))
        bank = root / "data" / subject / "paired_straight_bank_v1" / f"{task}.npz"
        key = f"{subject}:{task}:{seed}"
        previous = {"key": key, "object_id": subject, "task_id": task, "seed": seed,
                    "ks": 3, "tau0_c": trial["initial_c_star"]}
        if not trial.get("initial_hard_pass", True) or not trial["initial_c_star"] or trial["initial_c_star"] <= 0:
            by_id[(task, seed)] = dict(previous, skip="shared_initial_graph_excluded")
            continue
        import numpy as np

        blob = read(candidate_json)
        with np.load(candidate_npz, allow_pickle=False) as archive:
            top, initial = engine._top5(blob, archive, cfg)
        selected = engine._lex([initial, *top])
        if selected is None:
            raise ValueError(f"No graph-verified selection for {key}.")
        previous.update(selected_id=selected["id"], selected_c=selected["c"],
                        tau0=None, winner=None, executed_id=None, fallback=False)
        paths = [candidate_json, candidate_npz, bank]
        inputs = {path.relative_to(root).as_posix(): sha(path) for path in paths}
        pending.append({"key": key, "task_id": task, "seed": seed, "object_id": subject,
                        "previous": previous, "proposal_s": float(trial["preverification_runtime_s"]),
                        "candidate_json": candidate_json.relative_to(root).as_posix(),
                        "candidate_npz": candidate_npz.relative_to(root).as_posix(),
                        "bank_npz": bank.relative_to(root).as_posix(), "inputs": inputs})
    if pending:
        definition.run_cases(pending, out, engine, protocol)
        for row in rows(cache):
            by_id[(row["task_id"], row["seed"])] = row
    if set(by_id) != wanted:
        raise ValueError("Graph-handoff run did not cover its frozen task-seed pairs.")
    ordered = []
    for key in cases:
        row = by_id[key]
        if not row.get("skip"):
            row["frozen_proposal_clock_reused"] = False
            row["proposal_clock_source"] = "fresh_local_timing_trial"
        ordered.append(row)
    save(out / "rows.json", ordered)
    return []


def install_score_selection(root, job):
    from score_repair_adapter import install
    from new_experiment.experiments.e08_downstream_robot import run_fixed_m

    audit = install(root, job["args"]["object_id"])
    original = run_fixed_m.run

    def run(options):
        if options.max_new_tasks == 0:
            options.max_new_tasks = None
        return original(options)

    run_fixed_m.run = run
    return audit


def main():
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, save
    from new_experiment.ral_v2.analytic_rerun.__main__ import worker

    root, request = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    activate(root)
    sys.path.insert(0, str(root))
    from isolated_provenance import install as install_provenance
    from model_binding import install as bind_models
    from native_memory_policy import configure
    from wall_scene import install as use_paper_wall

    job = read(root / request)["job"]
    stage = job["stage"]
    memory = configure()
    binding = bind_models(root, job)
    wall = use_paper_wall(root, job)
    install_provenance(root)
    audit = {"measurement_platform": "single_host", "model_binding": binding,
             "native_memory": memory, "downstream_wall_amendment": wall}
    if stage == "ranking":
        install_ranking(root, job)
    if stage == "optimize":
        from verification_heap import install
        install()
    if stage == "timing":
        install_timing(root, job)
    if stage == "fig7":
        from new_experiment.ral_v2.analytic_rerun import studies
        studies.fig7 = graph_handoff
    if stage == "score_select":
        audit["score_input_repair"] = install_score_selection(root, job)
    save(root / job["output"] / "execution_overlay.json", audit)
    worker(root, request)


if __name__ == "__main__":
    main()

