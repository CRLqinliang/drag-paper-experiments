"""加载 GraspEnergyNetwork checkpoint，对窗口批量评估能量矩阵 E [W, M]。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch

# ebm_adapter.py 位于 Drag_project/experiment/lib/models/；上溯到 Drag_project 再定位训练侧代码
_DRAG_PROJECT = Path(__file__).resolve().parent.parent.parent.parent
_GRASP_MODEL_RELATED = _DRAG_PROJECT / "EBM" / "model_train_val" / "function" / "model_related.py"


def _load_grasp_energy_network_class():
    """Lazily load the legacy GraspEnergyNetwork class.

    Deferred so importing this module does not require the (possibly absent)
    training-side ``EBM/model_train_val`` tree; only code paths that actually
    construct the legacy grasp-only continuation EBM need this to succeed.
    """
    if not _GRASP_MODEL_RELATED.is_file():
        raise ImportError(f"找不到 GraspEnergyNetwork 定义文件: {_GRASP_MODEL_RELATED}")
    spec = importlib.util.spec_from_file_location(
        "experiment.lib.models._vendored_grasp_model_related",
        _GRASP_MODEL_RELATED,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块 spec: {_GRASP_MODEL_RELATED}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.GraspEnergyNetwork


from ..core.schemas import Window
from ..io.load_grasps import GraspPoseTable, load_grasp_pose_table
from .feature_builder import build_features_for_windows, feature_dim


def load_ebm_from_checkpoint(
    checkpoint_path: Union[str, Path],
    input_dim: int,
    hidden_dims: List[int],
    num_layers: int,
    dropout_rate: float,
    device: torch.device,
):
    GraspEnergyNetwork = _load_grasp_energy_network_class()
    path = Path(checkpoint_path)
    ck = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        state = ck["model_state_dict"]
    else:
        state = ck
    model = GraspEnergyNetwork(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _coerce_threshold_value(v: Any) -> float:
    if hasattr(v, "item"):
        return float(v.item())
    return float(v)


def get_optimal_threshold_from_checkpoint(ck: Any) -> Optional[float]:
    """
    读取训练保存的能量阈值（``optimal_threshold``：val 上 precision 约束下的安全阈值）。

    顺序：顶层 ``optimal_threshold``（最佳 checkpoint epoch 写入）→ ``val_metrics`` → ``train_metrics``。
    仅当 dict 中均无时返回 None；纯 ``model_state_dict`` 会得到 None。
    """
    if not isinstance(ck, dict):
        return None
    if "optimal_threshold" in ck:
        return _coerce_threshold_value(ck["optimal_threshold"])
    vm = ck.get("val_metrics")
    if isinstance(vm, dict) and "optimal_threshold" in vm:
        return _coerce_threshold_value(vm["optimal_threshold"])
    tm = ck.get("train_metrics")
    if isinstance(tm, dict) and "optimal_threshold" in tm:
        return _coerce_threshold_value(tm["optimal_threshold"])
    return None


class EBMRuntime:
    def __init__(
        self,
        model: GraspEnergyNetwork,
        grasp_table: GraspPoseTable,
        use_6d_rotation: bool,
        device: torch.device,
    ):
        self.model = model
        self.grasp_table = grasp_table
        self.use_6d_rotation = use_6d_rotation
        self.device = device
        self.input_dim = feature_dim(use_6d_rotation)

    @classmethod
    def from_config_paths(
        cls,
        checkpoint: Union[str, Path],
        grasp_pickle: Union[str, List[str], Path],
        use_6d_rotation: bool,
        hidden_dims: List[int],
        num_layers: int,
        dropout_rate: float,
        device: Optional[torch.device] = None,
    ) -> "EBMRuntime":
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = int(feature_dim(use_6d_rotation))
        model = load_ebm_from_checkpoint(checkpoint, d, hidden_dims, num_layers, dropout_rate, dev)
        gtable = load_grasp_pose_table(grasp_pickle)
        return cls(model, gtable, use_6d_rotation, dev)

    @torch.inference_mode()
    def forward_features(self, feat_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(feat_np).to(self.device, dtype=torch.float32)
        e = self.model(x).squeeze(-1)
        return e.cpu().numpy()

    def energies_for_object_grasps(
        self,
        pos: np.ndarray,
        rotmat: np.ndarray,
        epsilon_h: np.ndarray,
        grasp_ids: Sequence[int],
    ) -> np.ndarray:
        feat = build_features_for_windows(
            pos, rotmat, epsilon_h, grasp_ids, self.grasp_table, self.use_6d_rotation
        )
        return self.forward_features(feat)

    def evaluate_ebm_on_windows(
        self,
        windows: List[Window],
        num_grasps: int,
        batch_size: int = 256,
    ) -> np.ndarray:
        """E[w, m] 对所有 grasp id 0..M-1。

        每个窗口直接用其 ``pos_start`` (3,) / ``rotmat_start`` (3,3) 作为物体 3D 位姿，
        与 EBM 训练分布严格一致（含真实 z 与 stable_rotmat）。

        实现：对每个 grasp 子区间，把所有 window 的特征沿 batch 维拼成一次 ``forward_features``，
        使单条轨迹上所有 segment（窗）与 grasp 块尽量在同一次 GPU 批中算完（受 ``batch_size`` 行数上限约束）。
        """
        W = len(windows)
        M = int(num_grasps)
        if W == 0 or M == 0:
            return np.zeros((W, M), dtype=np.float32)
        out = np.zeros((W, M), dtype=np.float32)
        gids = list(range(M))
        max_rows = max(1, int(batch_size))
        s0 = 0
        while s0 < M:
            Wb = min(W, max_rows)
            Gb = max(1, min(M - s0, max_rows // max(Wb, 1)))
            for w_lo in range(0, W, Wb):
                w_hi = min(W, w_lo + Wb)
                w_slice = windows[w_lo:w_hi]
                Wloc = len(w_slice)
                g1 = min(s0 + Gb, M)
                chunk = gids[s0:g1]
                blocks: List[np.ndarray] = []
                for w in w_slice:
                    pos = np.asarray(w.pos_start, dtype=np.float32).reshape(3)
                    rot = np.asarray(w.rotmat_start, dtype=np.float32).reshape(3, 3)
                    eps = w.epsilon.astype(np.float32)
                    f = build_features_for_windows(
                        pos, rot, eps, chunk, self.grasp_table, self.use_6d_rotation
                    )
                    blocks.append(np.asarray(f, dtype=np.float32))
                x = np.concatenate(blocks, axis=0)
                e_flat = self.forward_features(x).reshape(Wloc, len(chunk))
                out[w_lo:w_hi, s0:g1] = e_flat.astype(np.float32)
            s0 += Gb
        return out


def evaluate_ebm_on_windows(
    windows: List[Window],
    num_grasps: int,
    model: GraspEnergyNetwork,
    grasp_table: GraspPoseTable,
    use_6d_rotation: bool,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """与 exp_plan Step 2 同名 API：返回 E[num_windows, num_grasps]。"""
    rt = EBMRuntime(model, grasp_table, use_6d_rotation, device)
    return rt.evaluate_ebm_on_windows(windows, num_grasps, batch_size=batch_size)
