"""Method registry aligned with the CURRENT paper/main.tex (j_shgdp_v1
protocol). Rewritten per the paper-method-alignment plan Sec. "对齐原则":
this file no longer defines the legacy ``abl_no_pose``/``abl_no_bal``
appendix rows (built on the retired one-stage/``J_bal`` objective) --
Exp.3 is now an APPENDIX-only component/optimizer ablation with the exact
nine rows from ``main.tex`` Sec. "Exp.~3: Component and Optimizer Ablation":
Random, local ``J_pos``, one-stage ``J_1dp`` (diagnostic only, see
``experiment/protocol_v2/softdp.py::one_stage_softdp_diagnostic``),
two-stage ``J_sdp`` only, Full w/o ``J_btl``, w/o ``J_dev``, w/o ``J_geo``,
Full+Adam, Full+Langevin.

The main paper body only reports Exp.1 (common-pool ranking) and Exp.2
(four operating cases); there is no "Exp.3" main-table entry -- see
``PAPER_TABLES["table_c_ablation"]`` below, which is explicitly
``appendix_only``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _sw(use_softdp, scope, pos, btl, dev, geom, optimizer="langevin"):
    """Objective-term switches for one method (plan Sec. 3.3/7).

    ``pos``/``btl``/``dev``/``geom`` gate ``J_pos``/``J_btl``/``J_dev``/
    ``J_geo`` respectively (``J_sdp`` is controlled separately via
    ``use_softdp``/``softdp_scope`` since Random and pointwise-only
    baselines skip the two-stage recursion entirely). ``optimizer`` in
    {"langevin", "adam"} picks the proposal search procedure (plan
    "Full+Adam"/"Full+Langevin" ablation rows;
    ``experiment/protocol_v2/proposal.py::adam_search``/``langevin_search``).
    """
    return {
        "use_softdp": use_softdp,
        "softdp_scope": scope,
        "pos_on": pos,
        "btl_on": btl,
        "dev_on": dev,
        "geom_on": geom,
        "optimizer": optimizer,
    }


@dataclass(frozen=True)
class MethodSpec:
    """Static configuration for one repair method."""
    switches: dict[str, Any] | None = None
    param_space: str = "ctrl_global"  # ctrl_global is the paper's only main-table space
    force_lambda_dev: float | None = None
    random_proposal: bool = False
    opt_steps_override: int | None = None
    display_name: str = ""
    appendix_only: bool = False


# Paper flagship: ``proposed`` = global B-spline control-point optimization
# with the full J_pr objective and Langevin search.
CORE_REPAIR_METHODS: tuple[str, ...] = (
    "initial",
    "proposed",
    "proposed_v2",
)

# Appendix-only Exp.3 component/optimizer ablation (main.tex tab:ablation_exp).
APPENDIX_ABLATION_METHODS: tuple[str, ...] = (
    "random_proposal",
    "abl_pos_only",
    "abl_1dp",
    "abl_sdp_only",
    "abl_no_btl",
    "abl_no_dev",
    "abl_no_geom",
    "proposed_adam",
    "proposed",  # "Full + Langevin", the flagship, doubles as the ablation ceiling row
)

METHOD_REGISTRY: dict[str, MethodSpec] = {
    "initial": MethodSpec(display_name="Initial (no-opt)"),
    # j_shgdp_v1 protocol_v2 integration (see repair_common._run_v2_proposed_method
    # and experiment/protocol_v2/README.md). Dispatched directly in
    # _run_one_method before this registry entry is consulted; ``switches``
    # is unused by this method and kept ``None`` only for METHOD_DISPLAY.
    "proposed_v2": MethodSpec(display_name="Proposed (protocol_v2, j_shgdp)"),
    "random_proposal": MethodSpec(
        switches=_sw(True, "full", True, True, True, True),
        random_proposal=True,
        opt_steps_override=0,
        display_name="Random proposals",
        appendix_only=True,
    ),
    "proposed": MethodSpec(
        switches=_sw(True, "full", True, True, True, True, optimizer="langevin"),
        display_name="Proposed (Full + Langevin)",
    ),
    "proposed_adam": MethodSpec(
        switches=_sw(True, "full", True, True, True, True, optimizer="adam"),
        display_name="Full + Adam",
        appendix_only=True,
    ),
    "abl_pos_only": MethodSpec(
        switches=_sw(False, "full", True, False, True, True),
        display_name=r"Local $J_{\rm pos}$",
        appendix_only=True,
    ),
    "abl_1dp": MethodSpec(
        switches=_sw(False, "one_stage", False, False, True, True),
        display_name=r"One-stage $J_{\rm 1dp}$",
        appendix_only=True,
    ),
    "abl_sdp_only": MethodSpec(
        switches=_sw(True, "full", False, False, False, False),
        display_name=r"Two-stage $J_{\rm esdp}$",
        appendix_only=True,
    ),
    "abl_no_btl": MethodSpec(
        switches=_sw(True, "full", True, False, True, True),
        display_name=r"w/o $J_{\rm btl}$",
        appendix_only=True,
    ),
    "abl_no_dev": MethodSpec(
        switches=_sw(True, "full", True, True, True, True),
        force_lambda_dev=0.0,
        display_name=r"w/o $J_{\rm dev}$",
        appendix_only=True,
    ),
    "abl_no_geom": MethodSpec(
        switches=_sw(True, "full", True, True, True, False),
        display_name=r"w/o $J_{\rm geo}$",
        appendix_only=True,
    ),
}

# Back-compat alias for summaries keyed by method name.
METHOD_DISPLAY: dict[str, str] = {
    m: spec.display_name or m for m, spec in METHOD_REGISTRY.items()
}

# Paper table definitions (methods + optional weight preset key).
#
# NOTE: table_b_four_case's four (case, preference) runs each use an
# INDEPENDENTLY BO-tuned weight preset (plan Sec. 5, "四 case BO"). The
# appendix ablation (table_c_ablation) deliberately does NOT reuse those
# presets -- it fixes one "intermediate operating point" shared by every
# row (plan Sec. 7, "不要复用 Exp.2 四 case 的 BO 最优权重").
PAPER_TABLES: dict[str, dict[str, Any]] = {
    "table_b_four_case": {
        "title": "Four operating cases (Exp.2)",
        "runs": (
            ("feasible", "preserve", "proposed"),
            ("feasible", "connectivity", "proposed"),
            ("infeasible", "preserve", "proposed"),
            ("infeasible", "connectivity", "proposed"),
        ),
        "weight_preset": "per_case_bo",  # see bo_common.py: one independent study per case
    },
    "table_c_ablation": {
        "title": "Appendix: component and optimizer ablation (fixed intermediate operating point)",
        # Order matches paper/main.tex tab:ablation_exp exactly.
        "methods": APPENDIX_ABLATION_METHODS,
        "case_filter": None,
        "weight_preset": "fixed_intermediate",  # NOT any four-case BO preset
        "appendix_only": True,
    },
    "exp1_consistency": {
        "title": "Common-pool ranking against HG-DP (Exp.1)",
        "methods": (),
        "case_filter": "feasible",
    },
}
