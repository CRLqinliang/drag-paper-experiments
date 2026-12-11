"""Keep five random-HG-DP processes alive.

Each process checks one trial and exits. The next trial starts in a new process,
so the memory growth inside HG-DP does not accumulate. Finished trials stay in
the jsonl and are skipped on resume.
"""
import subprocess
import sys

OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
WORKERS = 5


def main():
    waiting = list(OBJECTS)
    running = []
    while waiting or running:
        while waiting and len(running) < WORKERS:
            oid = waiting.pop(0)
            proc = subprocess.Popen(
                [
                    sys.executable, "-m",
                    "new_experiment.ral_v2.run_random_hgdp_budget",
                    "--object-id", oid,
                    "--max-tasks", "1",
                ],
            )
            running.append((proc, oid))
        if not running:
            return
        finished = None
        for i, (proc, _oid) in enumerate(running):
            if proc.poll() is not None:
                finished = i
                break
        if finished is None:
            running[0][0].wait()
            continue
        proc, oid = running.pop(finished)
        if proc.returncode == 2:
            waiting.append(oid)
        elif proc.returncode != 0:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
