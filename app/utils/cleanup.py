from __future__ import annotations

from pathlib import Path

from app.utils.file_utils import safe_delete


def cleanup_paths(paths: list[Path]) -> None:
    for path in paths:
        safe_delete(path)
