"""实验用 dataclass，避免在 runner 中散落无类型 dict。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np


@dataclass
class Trajectory:
    """离散 drag 轨迹：SE(2) 或 (pos3, rotmat3x3) 序列。"""

    se2: np.ndarray  # (N+1, 3) [x, y, theta]
    pos: np.ndarray  # (N+1, 3)
    rotmat: np.ndarray  # (N+1, 3, 3)
    trajectory_id: str = "0"
    meta: dict = field(default_factory=dict)


@dataclass
class Window:
    """多相位局部窗口 (phase r, 索引 j)."""

    phase: int
    j: int
    start_idx: int
    end_idx: int
    p_start_se2: np.ndarray
    p_end_se2: np.ndarray
    epsilon: np.ndarray  # (3,) 局部拖动向量
    pos_start: np.ndarray  # (3,) 真实 3D 位置（含 z）
    rotmat_start: np.ndarray  # (3, 3) 真实旋转矩阵（含 stable_rotmat）


@dataclass
class MainWindow:
    """主窗口 (试验三)：索引 j，对应 [jH, (j+1)H)."""

    j: int
    start_idx: int
    end_idx: int
    p_start_se2: np.ndarray
    p_end_se2: np.ndarray


@dataclass
class Exp1SampleResult:
    """实验一单样本结果。"""

    trajectory_id: str
    grasp_id: int
    y_true: int
    y_pred_strict: Optional[int] = None
    y_pred_relaxed: Optional[int] = None
    ebm_scores: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


@dataclass
class Exp2CorrelationResult:
    """实验二：某一组 (H, phase_setting, score_type) 的相关性。"""

    H: int
    phase_setting: str
    score_type: str
    spearman: float
    kendall_tau: Optional[float] = None
    rank_pair_acc: Optional[float] = None
    n_samples: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class Exp3SequenceResult:
    """实验三：单条轨迹、单方法的序列优化与 hard check。"""

    trajectory_id: str
    method: str
    z_seq: List[int] = field(default_factory=list)
    hard_success: bool = False
    num_regrasp_true: int = 0
    num_ik_switch_true: int = 0
    failure_step: Optional[int] = None
    failure_reason: Optional[str] = None
    extra: dict = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """从 JSON 加载后的配置（扁平字段 + 嵌套可放 extra）。"""

    # 路径
    exp_root: str = ""
    model_checkpoint: str = ""
    grasp_pickle: str = ""
    d_sw_pickle: Optional[str] = None
    d_path_pickle: Optional[str] = None
    # 实验一：trajectory cache 路径（单个 v2 .pkl 或分段 *_manifest.json）
    exp1_h: int = 4
    exp1_phase_setting: str = "single"
    exp1_precomputed_path: Optional[str] = None
    # EBM
    use_6d_rotation: bool = True
    hidden_dims: List[int] = field(default_factory=lambda: [512, 512, 512])
    num_layers: int = 3
    dropout_rate: float = 0.1
    # 实验参数
    gamma_feas: float = 0.0
    rho_min: float = 0.95
    H_list: List[int] = field(default_factory=lambda: [4, 8, 16])
    phase_settings: List[str] = field(default_factory=lambda: ["single", "two", "full"])
    beta: float = 1.0
    mix_a_avg: float = 1.0
    mix_a_max: float = 1.0
    mix_a_bn: float = 1.0
    lambda_rg: float = 0.1
    lambda_cone: float = 1.0
    lambda_bn: float = 1.0
    lambda_E: float = 1.0
    lambda_sw: float = 0.0
    max_k_h: int = 4
    # Hard check
    tau_joint: float = 0.5
    family_joints: tuple = (0, 2, 4)
    # 杂项
    device: str = "cuda"
    batch_size: int = 256
    seed: int = 42
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict, exp_root: str) -> "ExperimentConfig":
        fields = set(cls.__dataclass_fields__) - {"extra"}
        base: dict = {}
        for k in fields:
            if k in d:
                base[k] = d[k]
        ex: dict = {}
        if isinstance(d.get("extra"), dict):
            ex.update(d["extra"])
        for k, v in d.items():
            if k not in fields and k != "extra":
                ex[k] = v
        base["exp_root"] = exp_root
        return cls(**base, extra=ex)

    def to_json_dict(self) -> dict[str, Any]:
        """可 JSON 序列化的扁平 dict（供 run 目录 config.json、sweep 记录）。"""
        d: dict[str, Any] = {}
        for k in self.__dataclass_fields__:
            if k == "extra":
                continue
            v = getattr(self, k)
            if isinstance(v, tuple):
                v = list(v)
            d[k] = v
        d["extra"] = dict(self.extra)
        return d
