"""Lightweight tests for adaptive IC CLI resume/summary helpers (no GPU)."""
from __future__ import annotations

from experiment.pipelines.cli.run_ic_adaptive_repair import (
    build_runtime,
    cell_round_increments,
    new_by_round_from_tasks,
    resume_compatible,
    summarize_cells,
)
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


def _task(tid: str, success_round: int | None) -> dict:
    return {
        "task_id": tid,
        "recovered": success_round is not None,
        "success_round": success_round,
        "cumulative_by_round": {
            "R1": success_round is not None and success_round <= 1,
            "R2": success_round is not None and success_round <= 2,
            "R3": success_round is not None,
        },
    }


def test_build_runtime_includes_noise_lr():
    rt = build_runtime(
        phase="development",
        seed_rep=0,
        seed_base=0,
        lambda_btl=0.0,
        cut_window=1,
        noise_std=0.1,
        lr=0.02,
        knee_lambda_btl=0.0,
    )
    assert rt["noise_std"] == 0.1
    assert rt["lr"] == 0.02
    assert rt["knee_lambda_btl"] == 0.0
    assert rt["S_per_round"] == 10
    assert rt["K_per_round"] == 5
    print("PASS  test_build_runtime_includes_noise_lr")


def test_resume_compatible_matches_full_runtime():
    runtime = build_runtime(
        phase="development",
        seed_rep=0,
        seed_base=0,
        lambda_btl=0.0,
        cut_window=1,
        noise_std=0.1,
        lr=0.02,
        knee_lambda_btl=0.0,
    )
    task_ids = ["t0", "t1"]
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "runtime": dict(runtime),
        "task_ids": list(task_ids),
        "tasks": [{"task_id": "t0"}],
    }
    assert resume_compatible(blob, runtime=runtime, task_ids=task_ids)

    # Old bug: comparing before noise/lr were filled would fail once they exist.
    incomplete = dict(runtime)
    incomplete.pop("noise_std")
    incomplete.pop("lr")
    incomplete.pop("knee_lambda_btl")
    bad = {
        "protocol_version": PROTOCOL_VERSION,
        "runtime": incomplete,
        "task_ids": list(task_ids),
    }
    assert not resume_compatible(bad, runtime=runtime, task_ids=task_ids)
    print("PASS  test_resume_compatible_matches_full_runtime")


def test_cell_round_increments_and_delta3():
    tasks = [
        _task("a", 1),
        _task("b", 2),
        _task("c", 3),
        _task("d", None),
        _task("e", 3),
    ]
    new_by = new_by_round_from_tasks(tasks)
    assert new_by["round1"] == ["a"]
    assert new_by["round2"] == ["b"]
    assert new_by["round3"] == ["c", "e"]
    inc = cell_round_increments({
        "runtime": {"seed_rep": 0},
        "tasks": tasks,
        "new_by_round": new_by,
    })
    assert inc["n_new_round1"] == 1
    assert inc["n_new_round2"] == 1
    assert inc["n_new_round3"] == 2
    assert inc["n_recovered_r2"] == 2
    assert inc["n_recovered_r3"] == 4
    assert inc["delta3"] == 2
    assert inc["new_round3_task_ids"] == ["c", "e"]
    print("PASS  test_cell_round_increments_and_delta3")


def test_summarize_cells_gate_and_reproducibility():
    def _cell(seed_rep: int, new_rounds: dict[str, list[str]], n_tasks: int = 30):
        tasks = []
        for tid in new_rounds.get("round1", []):
            tasks.append(_task(tid, 1))
        for tid in new_rounds.get("round2", []):
            tasks.append(_task(tid, 2))
        for tid in new_rounds.get("round3", []):
            tasks.append(_task(tid, 3))
        # Pad failures.
        while len(tasks) < n_tasks:
            tasks.append(_task(f"fail_{seed_rep}_{len(tasks)}", None))
        recovered = [t["task_id"] for t in tasks if t["recovered"]]
        n = len(tasks)
        r1 = sum(1 for t in tasks if t["cumulative_by_round"]["R1"])
        r2 = sum(1 for t in tasks if t["cumulative_by_round"]["R2"])
        r3 = sum(1 for t in tasks if t["cumulative_by_round"]["R3"])
        return {
            "runtime": {"seed_rep": seed_rep},
            "R1": r1 / n,
            "R2": r2 / n,
            "R3": r3 / n,
            "recovered_task_ids": recovered,
            "mean_n_chains": 20.0,
            "mean_n_verifies": 10.0,
            "new_by_round": new_rounds,
            "tasks": tasks,
        }

    cells = [
        _cell(0, {
            "round1": ["a", "b"],
            "round2": ["c"],
            "round3": ["x", "y"],
        }),
        _cell(1, {
            "round1": ["a"],
            "round2": ["c", "d"],
            "round3": ["x", "z"],
        }),
        _cell(2, {
            "round1": ["a"],
            "round2": [],
            "round3": ["w"],  # only 1 new -> fails Δ3>=2 on this seed
        }),
    ]
    summary = summarize_cells(cells, phase="development", n_expected_seeds=3)
    assert summary["gate_a_seed0"]["pass"] is True
    assert summary["gate_a_seed0"]["delta3"] == 2
    assert summary["n_seeds_delta3_ge2"] == 2
    assert "x" in summary["round3_new_repeated_across_seeds"]
    assert summary["round3_reproducible"] is True
    assert summary["pass_24_of_30_each_seed"] is False
    assert any("Gate A PASS" in n for n in summary["stop_notes"])
    print("PASS  test_summarize_cells_gate_and_reproducibility")


def test_summarize_gate_a_fail():
    tasks = [_task("a", 1), _task("b", 2)] + [_task(f"f{i}", None) for i in range(28)]
    cell = {
        "runtime": {"seed_rep": 0},
        "R1": 1 / 30,
        "R2": 2 / 30,
        "R3": 2 / 30,
        "recovered_task_ids": ["a", "b"],
        "mean_n_chains": 10.0,
        "mean_n_verifies": 5.0,
        "new_by_round": new_by_round_from_tasks(tasks),
        "tasks": tasks,
    }
    summary = summarize_cells([cell], phase="development", n_expected_seeds=3)
    assert summary["gate_a_seed0"]["pass"] is False
    assert summary["gate_a_seed0"]["delta3"] == 0
    assert any("Gate A FAIL" in n for n in summary["stop_notes"])
    print("PASS  test_summarize_gate_a_fail")


if __name__ == "__main__":
    test_build_runtime_includes_noise_lr()
    test_resume_compatible_matches_full_runtime()
    test_cell_round_increments_and_delta3()
    test_summarize_cells_gate_and_reproducibility()
    test_summarize_gate_a_fail()
    print("ALL PASS test_adaptive_repair_cli")
