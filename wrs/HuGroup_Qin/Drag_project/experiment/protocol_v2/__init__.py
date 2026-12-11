"""Protocol v2: implementation of paper/main.tex (j_shgdp_v1 protocol).

This package is a from-scratch rewrite of the proposal surrogate (two-stage
EBM-SoftDP), the hard verifier (phase-expanded HG-DP with a fixed template
universe and all-path soft score J_shgdp), the lexicographic Preserve /
Connectivity selection rules, and the BO objectives used to tune the four
operating-case weight presets.

It intentionally does NOT reuse the legacy one-stage SoftDP, the legacy
top-P / C_min verifier contract, or the legacy weighted-sum selection rule
in ``experiment/pipelines/core/family_softdp.py`` and
``experiment/pipelines/core/full_dp.py``. Those modules are being phased out
as the paper's experiments migrate onto this package (see
``paper-method-alignment`` plan, section "对齐原则").

Every result artifact produced under this protocol must carry
``PROTOCOL_VERSION`` so that legacy caches (computed under the old
``C_min``/``J_hg`` top-P contract) can never be silently mixed in.
"""
from __future__ import annotations

PROTOCOL_VERSION = "j_shgdp_v1"

__all__ = ["PROTOCOL_VERSION"]
