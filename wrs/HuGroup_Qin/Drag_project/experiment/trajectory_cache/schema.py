"""v2 trajectory cache：根对象校验（pickle/JSON 载入后）。"""

from __future__ import annotations

from typing import Any

EXP1_V2_VERSION = 2


def validate_exp1_v2_cache_blob(blob: Any) -> None:
    """校验 ``version==2`` 的 trajectory cache 顶层结构。"""
    if not isinstance(blob, dict):
        raise ValueError("v2 cache 根须为 object/dict")
    if int(blob.get("version", -1)) != EXP1_V2_VERSION:
        raise ValueError(f"v2 cache 要求 version={EXP1_V2_VERSION}, got {blob.get('version')!r}")
    trs_any = blob.get("trajectories")
    if not isinstance(trs_any, list) or not trs_any:
        raise ValueError("v2 cache 须含非空 trajectories 列表")
    for i, tr in enumerate(trs_any):
        if not isinstance(tr, dict):
            raise ValueError(f"trajectories[{i}] 须为 object")
        if "trajectory_id" not in tr:
            raise ValueError(f"trajectories[{i}] 缺 trajectories.trajectory_id")
        if "pos" not in tr or "rotmat" not in tr:
            raise ValueError(
                f"trajectories[{i}] 须含真实 3D pos+rotmat 序列；旧的 se2-only cache 已弃用，请用 builder 重新生成"
            )
        gmap = tr.get("grasps")
        if not isinstance(gmap, dict):
            raise ValueError(f"trajectories[{i}].grasps 须为 object")
