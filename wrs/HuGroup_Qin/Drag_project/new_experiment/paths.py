"""Drag_project root and PYTHONPATH helpers for new_experiment."""
from __future__ import annotations

import sys
from pathlib import Path

NEW_EXPERIMENT_ROOT = Path(__file__).resolve().parent
DRAG_PROJECT_ROOT = NEW_EXPERIMENT_ROOT.parent


def ensure_pythonpath() -> Path:
    """Prepend Drag_project so ``new_experiment`` / ``experiment`` / ``family_aware_ebm`` import."""
    root = str(DRAG_PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return DRAG_PROJECT_ROOT
