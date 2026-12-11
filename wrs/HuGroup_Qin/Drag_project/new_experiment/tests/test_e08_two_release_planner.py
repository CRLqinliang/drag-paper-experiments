"""Regression checks for end-to-end, two-release segment boundaries."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from new_experiment.core.cstar1_skeletons import CStar1Skeleton
from new_experiment.core.cstar2_skeletons import CStar2Skeleton
from new_experiment.experiments.e08_downstream_robot import run


@pytest.fixture
def scene(monkeypatch):
    hops = [CStar1Skeleton(1, 0, 1, "regrasp", 0, 1, 0, 0),
            CStar1Skeleton(3, 1, 2, "regrasp", 1, 2, 0, 0)]
    obj = SimpleNamespace()
    calls = {"drag": [], "release": [], "home": [], "resolve": []}
    failure = {"stage": None}

    def resolve(robot, obj, grasp, pos, rot, family):
        calls["resolve"].append((grasp, int(pos[0])))
        return np.array([10.0 * grasp + pos[0]])

    def drag(robot, obj, grasp, pos, rot, seed, **kw):
        lo, hi = int(pos[0, 0]), int(pos[-1, 0])
        calls["drag"].append((grasp, lo, hi, seed.copy()))
        allowed = {0: (0, 1), 1: (1, 3), 2: (3, 4)}
        assert allowed[grasp][0] <= lo <= hi <= allowed[grasp][1]
        if failure["stage"] == f"drag_{grasp}":
            return {"success": False, "failure_type": "dense_drag_break"}
        # Distinct continuation endpoint, so a fresh IK solve cannot replace it.
        end = seed + (hi - lo) / 10.0
        return {"success": True, "end_jnv": end, "L_drag": float(hi - lo),
                "jv_list": list(range(hi - lo + 1))}

    def release(planner, robot, src, dst, obj, **kw):
        calls["release"].append((int(obj.pos[0]), src.copy(), dst.copy()))
        if failure["stage"] == f"release_{len(calls['release'])}":
            return {"success": False, "failure_type": "rrt_fail"}
        return {"success": True, "L_rel": 5.0, "L_depart": 1.0,
                "L_rrt": 3.0, "L_approach": 1.0, "rrt_direct": 2.0,
                "t_rel": 7.0, "t_rel_lb": 6.0}

    def home(*args, **kw):
        calls["home"].append(args)
        return {"success": True}

    monkeypatch.setattr(run, "resolve_mode_joint", resolve)
    monkeypatch.setattr(run, "check_dense_drag_segment", drag)
    monkeypatch.setattr(run, "plan_release_motion", release)
    monkeypatch.setattr(run, "plan_home_bracket", home)
    monkeypatch.setattr(run, "arm_time", lambda path: float(max(0, len(path) - 1)))
    kw = dict(robot=object(), planner=object(), obj_cmodel=obj,
              grasp_by_id={10: 0, 20: 1, 30: 2}, grasp_ids=[10, 20, 30],
              pos_seq=np.column_stack([np.arange(5), np.zeros((5, 2))]),
              rot_seq=np.tile(np.eye(3), (5, 1, 1)), mode_index=None,
              skeleton=CStar2Skeleton(*hops))
    return kw, calls, failure


def test_two_releases_cover_each_drag_segment_once_and_carry_joints(scene):
    kw, calls, _ = scene
    out = run.plan_cstar2_skeleton(**kw)
    assert out["success"] and out["completed_releases"] == 2
    assert [(g, lo, hi) for g, lo, hi, _ in calls["drag"]] == [(0, 0, 1), (1, 1, 3), (2, 3, 4)]
    assert [l for l, _, _ in calls["release"]] == [1, 3]
    np.testing.assert_allclose(calls["release"][0][1], [0.1])
    np.testing.assert_allclose(calls["drag"][1][3], calls["release"][0][2])
    np.testing.assert_allclose(calls["release"][1][1], [11.2])
    np.testing.assert_allclose(calls["drag"][2][3], calls["release"][1][2])
    assert calls["resolve"] == [(0, 0), (1, 1), (2, 3)]
    assert out["L_drag"] == 4.0 and out["L_full"] == 14.0
    assert out["t_arm"] == 18.0 and out["n_grip"] == 4


@pytest.mark.parametrize("failed,stage", [("drag_1", "drag_middle"), ("release_2", "release_2")])
def test_later_failure_never_counts_as_full_plan_success(scene, failed, stage):
    kw, calls, failure = scene
    failure["stage"] = failed
    out = run.plan_cstar2_skeleton(**kw)
    assert not out["success"] and out["completed_releases"] == 1
    assert out["failure_stage"] == stage
    assert len(calls["drag"]) == 2


def test_home_bracket_is_planned_once_for_global_endpoints(scene):
    kw, calls, _ = scene
    out = run.plan_cstar2_skeleton(**kw, with_home=True)
    assert out["success"] and len(calls["home"]) == 1
    args = calls["home"][0]
    np.testing.assert_allclose(args[3], out["start_jnv"])
    np.testing.assert_allclose(args[4], out["end_jnv"])
    np.testing.assert_array_equal(args[5], kw["pos_seq"][0])
    np.testing.assert_array_equal(args[7], kw["pos_seq"][-1])
