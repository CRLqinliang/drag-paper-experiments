import numpy as np
from rescue_original_witnesses import pose_tensors


def test_saved_numpy_poses_work_with_canonical_pose_conversion():
    from new_experiment.ral_v2.generate_known_feasible_tasks import _real_pose
    original={'pos0':np.array([.1,.2,.3]),'rot0':np.eye(3)}
    pos,rot=pose_tensors(original)
    p,r=_real_pose(np.array([.1,.2,0.]),np.array([.1,.2,0.]),pos,rot)
    np.testing.assert_allclose(p,original['pos0'],atol=1e-7)
    np.testing.assert_allclose(r,original['rot0'],atol=1e-7)
    assert isinstance(original['pos0'],np.ndarray)
