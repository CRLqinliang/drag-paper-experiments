"""预采轨迹 + hard check：v1 扁平 samples；v2 按 trajectory 存全 grasp 分支，可展平给 run_exp_1。"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from ..core.schemas import Trajectory
from experiment.trajectory_cache.schema import validate_exp1_v2_cache_blob

V1 = 1
V2 = 2


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def record_to_trajectory(rec: dict) -> Trajectory:
    """把一条预计算样本（dict）转成内存里的 ``Trajectory`` 对象。

    强制要求样本里有真实 3D 序列 ``pos`` (N+1, 3) 与 ``rotmat`` (N+1, 3, 3)；
    se2 字段可选（若有则直接用，没有则由 pose_to_se2 反推）。
    旧的 se2-only 数据已弃用，请用 builder 重新生成 cache。
    """
    tid = str(rec.get("trajectory_id", "0"))
    if "pos" not in rec or "rotmat" not in rec:
        raise ValueError(
            "precomputed 样本须含真实 pos+rotmat 序列；旧 se2-only cache 已弃用，请用 builder 重新生成"
        )
    pos = np.asarray(rec["pos"], dtype=np.float64)
    rotmat = np.asarray(rec["rotmat"], dtype=np.float64)
    _require(pos.shape[0] == rotmat.shape[0] and pos.shape[0] >= 2, "pos/rotmat 至少 2 个时刻")
    if "se2" in rec:
        se2 = np.asarray(rec["se2"], dtype=np.float64)
        _require(
            se2.ndim == 2 and se2.shape[1] == 3 and se2.shape[0] == pos.shape[0],
            "se2 形状应为 (N+1, 3) 且与 pos 长度对齐",
        )
    else:
        from ..trajectory.se2_utils import pose_to_se2

        se2 = np.stack([pose_to_se2(pos[i], rotmat[i]) for i in range(pos.shape[0])], axis=0)
    return Trajectory(
        se2=se2, pos=pos, rotmat=rotmat, trajectory_id=tid, meta=dict(rec.get("meta", {}))
    )


def _flatten_v2_to_samples(blob: dict) -> List[dict]:
    """每条 (trajectory, grasp) 一条样本；同一条 trajectory 的所有 grasp 共享 pos/rotmat ndarray。"""
    trs = blob.get("trajectories")
    _require(isinstance(trs, list) and trs, "v2 须含非空 trajectories")
    out: List[dict] = []
    for tr in trs:
        _require(isinstance(tr, dict), "trajectory 项须为 object")
        tid = str(tr["trajectory_id"])
        if "pos" not in tr or "rotmat" not in tr:
            raise ValueError("trajectory 须含真实 pos+rotmat（旧 se2-only cache 已弃用）")
        pos = np.asarray(tr["pos"], dtype=np.float64)
        rotm = np.asarray(tr["rotmat"], dtype=np.float64)
        se2 = np.asarray(tr["se2"], dtype=np.float64) if "se2" in tr else None
        gmap = tr.get("grasps")
        _require(isinstance(gmap, dict), "trajectory.grasps 须为 object")
        for gk, gdata in gmap.items():
            gid = int(gk)
            _require(isinstance(gdata, dict), f"grasps[{gk}] 须为 object")
            y = gdata.get("y_true", gdata.get("y"))
            _require(y is not None, f"grasps[{gk}] 须含 y_true")
            yv = 1.0 if (y is True or y == 1 or y == 1.0) else 0.0
            meta = {
                "K_star": gdata.get("K_star"),
                "failure_step": gdata.get("failure_step"),
                "failure_reason": gdata.get("failure_reason"),
            }
            sample: dict = {
                "trajectory_id": tid,
                "grasp_id": gid,
                "y_true": yv,
                "pos": pos,
                "rotmat": rotm,
                "meta": meta,
            }
            if se2 is not None:
                sample["se2"] = se2
            if "Q" in gdata:
                sample["Q"] = gdata["Q"]
            out.append(sample)
    return out


def _load_raw(path: Path) -> Any:
    p = str(path).lower()
    if p.endswith((".pkl", ".pickle")):
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_precomputed_exp1(path: str | Path) -> Tuple[int, List[dict], dict]:
    """
    支持:
    - v1: ``{ "version": 1, "samples": [ ... ] }`` JSON（要求每条样本含 pos+rotmat）
    - v2: ``{ "version": 2, "trajectories": [ ... ] }`` pickle 或 JSON
    - 分段: ``*_manifest.json``（format=trajectory_cache_v2_parts）
    返回 (version, samples, cache_meta)；samples 为扁平列表，cache_meta 来自 blob["meta"]。
    v2 样本含 Q 字段（每 pose 的 IK 解集），供 window-level y_true 计算使用。
    """
    p = Path(path).expanduser().resolve()
    blob: Any = _load_raw(p)
    _require(isinstance(blob, dict), "根对象须为 object")
    if blob.get("format") == "trajectory_cache_v2_parts":
        parts = blob.get("parts")
        _require(isinstance(parts, list) and len(parts) > 0, "manifest.parts 须为非空列表")
        samples_acc: List[dict] = []
        meta0: dict = {}
        for ent in sorted(parts, key=lambda e: int(e.get("part_index", 0))):
            sub = _load_raw(Path(str(ent["path"])))
            validate_exp1_v2_cache_blob(sub)
            if not meta0:
                meta0 = dict(sub.get("meta", {}))
            samples_acc.extend(_flatten_v2_to_samples(sub))
        if not samples_acc:
            raise ValueError("分段 v2 展平后 samples 为空")
        return V2, samples_acc, meta0
    ver = int(blob.get("version", 1))
    if ver == V1:
        samples = blob.get("samples")
        _require(isinstance(samples, list) and len(samples) > 0, "samples 须为非空列表")
        for i, s in enumerate(samples):
            _require(isinstance(s, dict), f"samples[{i}] 须为 object")
            _require("grasp_id" in s and "y_true" in s, f"samples[{i}] 须含 grasp_id, y_true")
            _require(
                "pos" in s and "rotmat" in s,
                f"samples[{i}] 须含真实 pos+rotmat（旧 se2-only 已弃用）",
            )
        return V1, list(samples), {}
    if ver == V2:
        samples = _flatten_v2_to_samples(blob)
        if not samples:
            raise ValueError("v2 展平后 samples 为空")
        return V2, samples, dict(blob.get("meta", {}))
    raise ValueError(f"不支持的 version={ver}，需 {V1} 或 {V2}")


def load_v2_cache(path: str | Path) -> dict:
    """加载完整 v2 缓存（含每 grasp 的 Q 等），供实验三等使用。可为单文件或分段 manifest JSON。"""
    p = Path(path).expanduser().resolve()
    blob: Any = _load_raw(p)
    if isinstance(blob, dict) and blob.get("format") == "trajectory_cache_v2_parts":
        parts = blob.get("parts")
        _require(isinstance(parts, list) and len(parts) > 0, "manifest.parts 须为非空列表")
        trs_acc: List = []
        meta0: dict | None = None
        for ent in sorted(parts, key=lambda e: int(e.get("part_index", 0))):
            sub = _load_raw(Path(str(ent["path"])))
            validate_exp1_v2_cache_blob(sub)
            if meta0 is None:
                meta0 = dict(sub["meta"])
                for k in ("part_index", "global_trajectory_offset", "n_trajectories_total"):
                    meta0.pop(k, None)
            trs_acc.extend(sub["trajectories"])
        meta0 = meta0 or {}
        meta0["n_trajectories"] = len(trs_acc)
        return {"version": 2, "meta": meta0, "trajectories": trs_acc}
    validate_exp1_v2_cache_blob(blob)
    return blob


def load_any_cache(path: str | Path) -> dict:
    """Load any supported cache format and return a v2-compatible blob.

    Supports:
    - trajectory_cache v2 (single pkl or manifest JSON)
    - grasp_mask_nrg_bins cache (from build_grasp_mask_cache.py)

    Returns a dict with ``version``, ``meta``, ``trajectories`` keys,
    compatible with ``load_v2_cache`` consumers.
    """
    p = Path(path).expanduser().resolve()
    blob: Any = _load_raw(p)
    if isinstance(blob, dict) and blob.get("format") == "grasp_mask_nrg_bins":
        # delegate to the grasp-mask loader
        from experiment.trajectory_cache.build_grasp_mask_cache import load_grasp_mask_cache
        return load_grasp_mask_cache(p)
    return load_v2_cache(p)
