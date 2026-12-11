"""Run the frozen Drag paper experiments on one Linux workstation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
PROJECT = Path("wrs/HuGroup_Qin/Drag_project")
RAL = PROJECT / "ral_v2"
CAMPAIGN = RAL / "analytic_g20_100k80_20261126"
TRAINING = RAL / "ebm_g20_100ktrain_20ktest_20261126"
FROZEN_STAGES = {"train", "freeze"}
STUDIES = {
    "ranking": {"ranking"},
    "optimization": {"merge"},
    "timing": {"timing"},
    "downstream": {"score_select", "downstream", "fig7"},
    "sensitivity": {"sensitivity", "ranking"},
    "all": {"summary"},
}
SOURCE_TREE_TAG = "drag-single-host-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def manifest(root=ROOT):
    campaign = root / CAMPAIGN
    m = read(campaign / "manifest.json")
    content = dict(m)
    expected = content.pop("manifest_hash")
    if digest(content) != expected:
        raise ValueError("Campaign manifest checksum does not match.")
    jobs = read(campaign / "jobs.json")
    if digest(jobs) != m["jobs_hash"]:
        raise ValueError("Experiment job definitions differ from the frozen manifest.")
    if m["unresolved_inputs"]:
        raise ValueError(f"Unresolved inputs in frozen manifest: {m['unresolved_inputs']}")
    return m, jobs


def selected_jobs(jobs, section):
    for job in jobs.values():
        if unknown := set(job["deps"]) - jobs.keys():
            raise ValueError(f"Unknown dependencies of {job['id']}: {sorted(unknown)}")
    todo = [key for key, job in jobs.items() if job["stage"] in STUDIES[section]]
    selected = set()
    while todo:
        key = todo.pop()
        if key not in selected:
            selected.add(key)
            todo.extend(jobs[key]["deps"])
    order = TopologicalSorter({key: jobs[key]["deps"] for key in sorted(selected)})
    return [jobs[key] for key in order.static_order()]


def checksums():
    entries = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, text = line.split("  ", 1)
        rel = PurePosixPath(text)
        if rel.is_absolute() or "\\" in text or any(p == ".." or ":" in p for p in rel.parts):
            raise ValueError(f"Invalid bundle path: {text}")
        entries[Path(*rel.parts)] = expected
    return entries


def verify_inputs(entries, root=ROOT):
    problems = []
    if os.name == "nt" and not str(root).startswith("\\\\?\\"):
        root = Path("\\\\?\\" + str(root.absolute()))
    for rel, expected in entries.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"Missing {rel.as_posix()}")
        elif sha(path) != expected:
            problems.append(f"Changed {rel.as_posix()}")
    if problems:
        raise ValueError("\n".join(problems[:30]) + f"\n{len(problems)} input failures.")
    return len(entries)


def required_assets(entries, m, jobs):
    campaign = ROOT / CAMPAIGN
    training = ROOT / TRAINING
    binding = read(campaign / "model_binding.json")
    required = set()
    for obj in m["objects"]:
        cohorts = read(campaign / "data" / obj / "paired_cohorts.json")
        for phase in ("refinement_test", "repair_test"):
            if len(cohorts[phase]) != 60 or len(set(cohorts[phase])) != 60:
                raise ValueError(f"Unexpected frozen task count for {obj} {phase}.")
            for task in cohorts[phase]:
                required.add(CAMPAIGN / "data" / obj / "paired_straight_bank_v1" / f"{task}.npz")
        required.add(CAMPAIGN / "data" / obj / "full_plan_policy_manifest.json")
        for variant in ("fa", "go"):
            record = binding["objects"][obj][variant]
            checkpoint = CAMPAIGN / record["checkpoint"]
            if entries.get(checkpoint) != record["sha256"]:
                raise ValueError(f"Incorrect paper checkpoint: {obj} {variant}.")
            required.add(checkpoint)
        ready = read(training / "data" / obj / "dataset" / "ready.json")
        for rel, expected in ready["exports"].items():
            key = TRAINING / rel
            if entries.get(key) != expected:
                raise ValueError(f"Incorrect final training input: {key}")
            required.add(key)
    for job in jobs.values():
        if job["stage"] == "ranking":
            required.add(CAMPAIGN / "inputs" / job["args"]["object_id"] / "ranking"
                         / f"{job['args']['task']['task_id']}.npz")
            required.add(CAMPAIGN / "baseline_rankings" / f"{job['id']}.json")
    for rel in ("fig9_c0_sensitivity_20261127/protocol.json",
                "fig9_dense_c0_sensitivity_20261127/protocol.json",
                "fig9_dense_c0_sensitivity_20261127/cohort.json",
                "alpha_e_new_ebm_g20_20261127/protocol.json",
                "analytic_g20_100k80_20261126/historical_ranking_metadata.json",
                "analytic_g20_100k80_20261126/timing_sampling_amendment.json"):
        required.add(RAL / rel)
    if missing := required - entries.keys():
        raise ValueError("\n".join(f"Missing from bundle manifest: {p}" for p in sorted(missing)[:20]))


def seed_input_paths(entries):
    restored = read(ROOT / "reproduction/restored-files.json")
    studies = {"fig9_c0_sensitivity_20261127", "fig9_dense_c0_sensitivity_20261127",
               "alpha_e_new_ebm_g20_20261127"}
    fixed_reference = {
        "fig7_graph_reuse_20261128/protocol.json",
        "fig7_graph_reuse_20261128/component_reuse_v3/PREPARED.json",
        "fig7_graph_reuse_20261128/component_reuse_v3/c2_supplement/READY.json",
    }
    for rel, expected in entries.items():
        label = restored.get(rel.as_posix(), {}).get("role", "")
        if rel.is_relative_to(CAMPAIGN):
            sub = rel.relative_to(CAMPAIGN)
            if sub.as_posix() in fixed_reference or (
                sub.parts[0] == "artifacts" and len(sub.parts) == 3
                and sub.parts[1].startswith("freeze_") and sub.name == "migration_audit.json"
            ):
                yield rel, expected
                continue
            if sub.parts[0] in {"artifacts", "external_baselines.json"} and label not in {"score_masks", "c2_input"}:
                continue
        if label == "reference":
            continue
        if rel.is_relative_to(TRAINING):
            sub = rel.relative_to(TRAINING)
            if sub.parts[0] == "artifacts":
                continue
        if rel.is_relative_to(RAL):
            sub = rel.relative_to(RAL)
            if sub.parts[0] in studies:
                if sub.parts[0] == "alpha_e_new_ebm_g20_20261127" and rel.suffix != ".py":
                    continue
                if label != "sensitivity" and rel.suffix != ".py":
                    continue
        yield rel, expected


def prepare(destination, entries, identity):
    stamp = destination / ".reproduction.json"
    if stamp.exists():
        if read(stamp) != identity:
            raise ValueError(f"{destination} contains a run with a different input or execution configuration.")
        return
    pending = destination / ".preparation.json"
    if pending.exists():
        if read(pending) != identity:
            raise ValueError(f"{destination} contains a different interrupted preparation.")
    else:
        if any(p.name != ".run.lock" for p in destination.iterdir()):
            raise ValueError(f"Use an empty output directory: {destination}")
        save(pending, identity)
    for rel, expected in seed_input_paths(entries):
        target = destination / rel
        if target.is_file() and sha(target) == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
        if sha(target) != expected:
            raise ValueError(f"Copied input failed verification: {rel}")
    save(stamp, identity)
    pending.unlink(missing_ok=True)


def platform_info(require_cuda=True):
    if sys.platform != "linux":
        raise ValueError("Experiments require Linux with CUDA. The verify and plan commands also work on Windows.")
    from importlib.metadata import version
    import torch

    cuda = torch.cuda.is_available()
    if require_cuda and not cuda:
        raise ValueError("PyTorch cannot see a CUDA device. Install a CUDA-enabled PyTorch build.")
    packages = {name: version(name) for name in
                ("torch", "numpy", "scipy", "cma", "panda3d", "matplotlib", "PyYAML", "toppra")}
    return {"node": os.uname().nodename, "machine": os.uname().machine,
            "processors": os.cpu_count(), "gpu": torch.cuda.get_device_name() if cuda else None,
            "cuda": torch.version.cuda, "python": sys.version.split()[0], "packages": packages}


def source_done(root, job, m, fingerprint):
    """Record exactly which supplied inputs fulfilled a prerequisite."""
    obj = job["args"]["object_id"]
    if job["stage"] == "train":
        binding = read(root / "model_binding.json")
        model = binding["objects"][obj][job["args"]["variant"]]
        rel = model["checkpoint"]
        exports = {rel: model["sha256"]}
    else:
        data = Path("data") / obj
        cohorts = read(root / data / "paired_cohorts.json")
        paths = [data / "paired_cohorts.json", data / "full_plan_policy_manifest.json",
                 data / "paired_audit_v1/tasks.jsonl"]
        paths.extend(data / "paired_straight_bank_v1" / f"{task}.npz"
                     for key in ("refinement_test", "repair_test") for task in cohorts[key])
        exports = {p.as_posix(): sha(root / p) for p in paths}
    for rel, expected in exports.items():
        if sha(root / rel) != expected:
            raise ValueError(f"Frozen prerequisite changed: {rel}")
    payload = {"fingerprint": fingerprint, "job_id": job["id"],
               "stage": job["stage"], "source": "frozen_paper_input",
               "manifest_hash": m["manifest_hash"], "branch_convention": m["branch_convention"],
               "exports": exports, "result_hash": digest(exports)}
    save(root / job["output"] / "done.json", payload)


def read_done(root, job, fingerprint):
    marker = root / job["output"] / "done.json"
    if not marker.is_file():
        return None
    state = read(marker)
    if state.get("fingerprint") != fingerprint or state.get("result_hash") != digest(state["exports"]):
        raise ValueError(f"Run state does not match the requested job: {job['id']}")
    for rel, expected in state["exports"].items():
        path = root / rel
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Saved output changed for {job['id']}: {rel}")
    return state


def launch(destination, argv, log):
    project = destination / PROJECT
    campaign = destination / CAMPAIGN
    env = dict(os.environ, DRAG_RAL_ROOT=str(campaign / "data"),
               DRAG_CONFIG_DIR=str(campaign / "configs"), PYTHONPATH=os.pathsep.join(map(str, (destination, project))),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MPLBACKEND="Agg")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(f"\n{argv!r}\n")
        result = subprocess.run([sys.executable, *map(str, argv)], env=env,
                                cwd=project, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Experiment process exited {result.returncode}. See {log}.")


def run_jobs(destination, ordered, m):
    root = destination / CAMPAIGN
    done = {}
    for index, job in enumerate(ordered, start=1):
        key = job["id"]
        fp = digest({"manifest": m["manifest_hash"], "job": job,
                     "dependencies": {k: done[k]["result_hash"] for k in job["deps"]}})
        existing = read_done(root, job, fp)
        if existing is None:
            print(f"[{index}/{len(ordered)}] {key}", flush=True)
            if job["stage"] in FROZEN_STAGES:
                source_done(root, job, m, fp)
            else:
                request = root / "requests" / (key + ".json")
                save(request, {"job": job, "fingerprint": fp, "host": "local"})
                launch(destination, (ROOT / "reproduction/paper_worker.py",
                                     root, request.relative_to(root)),
                       root / job["output"] / "stdout.log")
            existing = read_done(root, job, fp)
            if existing is None:
                raise RuntimeError(f"No completion record written for {key}.")
        done[key] = existing
    return done


def related_studies(destination, section):
    from reproduction.paper_studies import run_c2, run_sensitivity

    if section in {"all", "downstream"}:
        run_c2(destination, destination / CAMPAIGN, launch, read, save, sha)
    if section in {"all", "sensitivity"}:
        run_sensitivity(destination, destination / PROJECT, launch, read, save, sha)


def run(destination, section, m, jobs, entries):
    import fcntl

    host = platform_info()
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"release": SOURCE_TREE_TAG, "manifest": m["manifest_hash"],
                    "bundle": sha(ROOT / "SHA256SUMS"), "platform": host}
        if not (destination / ".reproduction.json").is_file():
            verify_inputs(dict(seed_input_paths(entries)))
        prepare(destination, entries, identity)
        root = destination / CAMPAIGN
        save(root / "hosts.json", {"local": host})
        run_jobs(destination, selected_jobs(jobs, section), m)
        related_studies(destination, section)
        if section == "all":
            launch(destination, (ROOT / "reproduction/paper_figures.py", root,
                                 destination / "paper-results"),
                   destination / "logs/paper-figures.log")
        print(f"Run outputs: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "plan", "run", "collect", "train"))
    parser.add_argument("--study", choices=STUDIES, default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        m, jobs = manifest()
        entries = checksums()
        required_assets(entries, m, jobs)
        if args.command == "verify":
            print(f"Verified {verify_inputs(entries):,} bundle files.")
        elif args.command == "plan":
            chosen = selected_jobs(jobs, args.study)
            counts = Counter(job["stage"] for job in chosen)
            print(json.dumps({"manifest": m["manifest_hash"], "jobs": counts,
                              "frozen_checkpoints_and_cohorts": sorted(FROZEN_STAGES),
                              "additional_final_sensitivity": args.study in {"all", "sensitivity"}},
                             indent=2))
        else:
            destination = (args.output or ROOT / "runs" /
                           ("paper" if args.command == "run" else args.command)).resolve()
            if ROOT.is_relative_to(destination) or (
                destination.is_relative_to(ROOT) and not destination.is_relative_to(ROOT / "runs")
            ):
                raise ValueError("Choose an output outside the source folders.")
            if args.command == "run":
                run(destination, args.study, m, jobs, entries)
            else:
                import fcntl
                host = platform_info(require_cuda=args.command == "train")
                destination.mkdir(parents=True, exist_ok=True)
                with (destination / ".run.lock").open("a", encoding="utf-8") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    identity = {"release": SOURCE_TREE_TAG, "manifest": m["manifest_hash"],
                                "bundle": sha(ROOT / "SHA256SUMS"), "platform": host,
                                "scope": "training"}
                    if not (destination / ".reproduction.json").is_file():
                        verify_inputs(dict(seed_input_paths(entries)))
                    prepare(destination, entries, identity)
                    launch(destination, (ROOT / "reproduction/paper_training.py", destination / TRAINING,
                                         args.command), destination / "logs" / f"{args.command}.log")
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

