"""加载 D_sw pickle（与 train.py load_dsw_samples 行为一致）。"""

from __future__ import annotations

import pickle
from typing import List, Optional, Union


def load_dsw_samples(
    data_paths: Union[str, List[str]],
    data_range: Optional[int] = None,
) -> list:
    if isinstance(data_paths, str):
        paths = [p.strip() for p in data_paths.split(",") if p.strip()]
    else:
        paths = [str(p).strip() for p in data_paths if str(p).strip()]
    all_samples = []
    for p in paths:
        with open(p, "rb") as f:
            blob = pickle.load(f)
        samples = blob["samples"] if isinstance(blob, dict) and "samples" in blob else blob
        all_samples.extend(samples)
    if data_range is not None and int(data_range) > 0:
        all_samples = all_samples[: int(data_range)]
    return all_samples
