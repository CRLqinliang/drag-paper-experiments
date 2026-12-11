"""Re-run the paper's original geometry labeling or EBM training locally."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys


def verify(root, hashes):
    from data import sha

    for relative, expected in hashes.items():
        file = root / relative
        if not file.is_file() or sha(file) != expected:
            raise ValueError(f"Paper training input is absent or changed: {file}")


def execute_job(root, job):
    import data
    from data import read, save, sha
    import worker

    data.activate()
    verify(root, read(root / "code_manifest.json"))
    verify(root, job.get("expected_inputs", {}))
    if sha(root / "protocol.json") != job["protocol_sha256"]:
        raise ValueError("The original EBM training protocol changed.")
    output = root / job["output"]
    output.mkdir(parents=True, exist_ok=True)
    if job["stage"] == "label":
        worker.label(job, output)
        names = [output / "labels.npz", output / "metrics.json"]
    else:
        worker.train(job, output)
        model = root / "data" / job["object_id"] / "models" / job["variant"]
        names = [model / "checkpoints/best.pt", model / "checkpoints/latest.pt",
                 model / "calibration_report.json", output / "comparison.json"]
    exports = {p.relative_to(root).as_posix(): sha(p) for p in names}
    save(output / "done.json", {"job": job, "protocol_sha256": job["protocol_sha256"],
                                "exports": exports, "single_host": True})


def main(root, command, key=None):
    sys.path.insert(0, str(root / "code"))
    from data import assemble, read, save, sha

    jobs = read(root / "jobs.json")
    if key is not None:
        execute_job(root, jobs[key])
        return
    stage = {"collect": "label", "train": "train"}[command]
    active = [job for job in jobs.values() if job["stage"] == stage]
    per_object = defaultdict(list)
    for i, job in enumerate(active, start=1):
        output = root / job["output"]
        marker = output / "done.json"
        per_object[job["object_id"]].append(job)
        if marker.is_file():
            done = read(marker)
            if not done.get("single_host") or done["job"] != job:
                raise ValueError(f"Unexpected prior training job record: {marker}")
            verify(root, done["exports"])
            continue
        print(f"[{i}/{len(active)}] {job['id']}", flush=True)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "stdout.log").open("a", encoding="utf-8", buffering=1) as stream:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root),
                                     command, job["id"]], stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{job['id']} failed. See {output / 'stdout.log'}.")
    if command == "collect":
        for obj, parts in per_object.items():
            marker = root / "data" / obj / "local_collection.json"
            if marker.is_file():
                verify(root, read(marker)["exports"])
                continue
            assemble(obj, parts)
            ready = root / "data" / obj / "dataset/ready.json"
            save(marker, {"exports": read(ready)["exports"],
                          "ready_sha256": sha(ready), "label_jobs": len(parts)})
    print(json.dumps({"completed": len(active), "stage": command, "output": str(root)}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

