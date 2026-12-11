"""Drag_project 根路径与 sys.path 注入（供 runners / datasets CLI 统一调用）。"""

from __future__ import annotations

import sys
from pathlib import Path

# experiment/paths.py -> parent = experiment, parent.parent = Drag_project
DRAG_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _prepend(path: Path) -> None:
    s = str(path.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


def drag_project_root_containing(start: str | Path) -> Path:
    """从任意脚本路径向上查找含 ``experiment/__init__.py`` 的 Drag_project 根目录。"""
    p = Path(start).resolve()
    for anc in [p.parent, *p.parents]:
        if (anc / "experiment" / "__init__.py").is_file():
            return anc
    raise RuntimeError(f"无法从 {start!r} 解析 Drag_project 根（未找到 experiment/__init__.py）")


def ensure_wrs_pythonpath_from_drag_root(drag_root: Path | None = None) -> None:
    """给定 Drag_project 根（默认 ``DRAG_PROJECT_ROOT``），按三层父目录注入外层仓库根。"""
    root = drag_root or DRAG_PROJECT_ROOT
    outer = root.parents[2] if len(root.parents) > 2 else root.parent
    _prepend(outer)
