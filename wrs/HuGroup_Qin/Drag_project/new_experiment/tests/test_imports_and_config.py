"""Smoke: config load + core imports (no WRS)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.common.config import load_config
from new_experiment.core import PROTOCOL_VERSION
from new_experiment.core.mask_cache import cache_key, save_mask_entry, load_mask_entry
import numpy as np
import tempfile


def test_config_and_lambda_pair():
    cfg = load_config()
    assert cfg.protocol_version == "drag_v8"
    assert PROTOCOL_VERSION == "drag_v8"
    lam_rg, lam_sw = cfg.lambda_pair(1.0)
    assert abs(lam_rg + lam_sw - 1.0) < 1e-9
    assert abs(lam_rg - lam_sw) < 1e-9


def test_mask_cache_roundtrip():
    se2 = np.linspace(0, 1, 10 * 3).reshape(10, 3)
    valid = np.ones((10, 8), dtype=bool)
    drag = np.ones((9, 8), dtype=bool)
    log_w = np.full((3, 3), -np.inf)
    log_w[0, 0] = 0.0
    key = cache_key(se2, tau_joint=0.3, resample_kwargs={"a": 1}, grasp_ids=[0, 1])
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"{key}.npz"
        save_mask_entry(
            path, key=key, se2=se2, valid=valid, drag_valid=drag,
            log_w_rs=log_w, tau_joint=0.3, resample_kwargs={"a": 1}, grasp_ids=[0, 1],
        )
        got = load_mask_entry(path)
        assert got["key"] == key
        assert got["valid"].shape == valid.shape
        assert np.allclose(got["log_w_rs"][0, 0], 0.0)


if __name__ == "__main__":
    test_config_and_lambda_pair()
    test_mask_cache_roundtrip()
    print("ok")
